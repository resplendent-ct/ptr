"""Public-data diagnosis, measured route utility and bounded experiment allocation.

No hidden metrics enter this module. History only transfers ranking evidence;
exact parent/data/plan identity is required for suppressing exhausted probes.
"""
import math
import numpy as np


def _signature(data, include_covariance=True):
    x=np.asarray(data['x']);y=np.asarray(data['y'])
    scale=np.maximum(x.std(0),1e-6);mean=x.mean(0)
    result=dict(rows=len(x),mean=mean.tolist(),scale=scale.tolist(),
                target_quantiles=np.quantile(y,[0,.1,.5,.9,1]).tolist(),
                quantiles=np.quantile(x,[.1,.5,.9],axis=0).tolist())
    if include_covariance and x.shape[1]<=128:
        z=(x-mean)/scale;result['covariance']=(z.T@z/len(z)).tolist()
    return result


def _near(a,b):
    if not isinstance(a,dict) or not isinstance(b,dict):return False
    try:
        if not .88<=a['rows']/max(1,b['rows'])<=1.12:return False
        ma=np.asarray(a['mean']);mb=np.asarray(b['mean']);sa=np.asarray(a['scale']);sb=np.asarray(b['scale'])
        if ma.shape!=mb.shape or sa.shape!=sb.shape:return False
        delta=np.abs(ma-mb)/np.maximum((sa+sb)*.5,1e-6)
        scale=np.abs(np.log(np.maximum(sa,1e-6)/np.maximum(sb,1e-6)))
        qa=np.asarray(a['target_quantiles']);qb=np.asarray(b['target_quantiles'])
        target=np.max(abs(qa-qb))/max(float(qb[-1]-qb[0]),1.)
        return bool(np.mean(delta)<=.05 and np.quantile(delta,.95)<=.15 and np.quantile(scale,.95)<=.15 and target<=.05)
    except (KeyError,ValueError,TypeError):return False


def similar_projection(current,previous):
    a=current.get('projection_signature',{});b=previous.get('projection_signature',{})
    return all(_near(a.get(split),b.get(split)) for split in ('training','validation'))


def diagnose(key, training, validation, metrics, history, projection=None):
    previous_signature=next((r.get('diagnosis',{}).get('projection_signature') for r in reversed(history)
        if projection is not None and r.get('projection')==projection and r.get('diagnosis',{}).get('projection_signature')),None)
    signature=previous_signature or dict(training=_signature(training),validation=_signature(validation,include_covariance=False))
    train_sig=signature['training'];val_sig=signature['validation']
    shift=np.abs(np.asarray(val_sig['mean'])-np.asarray(train_sig['mean']))/np.asarray(train_sig['scale'])
    v=np.asarray(validation['x'])
    result={'feature_shift_mean':float(np.mean(np.minimum(shift,100))),
            'feature_shift_max':float(np.max(np.minimum(shift,100))),
            'shifted_feature_fraction':float(np.mean(shift>1)),
            'train_rows':len(training['x']),'validation_rows':len(v),
            'projection_signature':signature,'signature_reused':previous_signature is not None}
    metric='accuracy' if key=='A' else 'mae' if key=='B' else 'rmse'
    previous=next((r for r in reversed(history) if r.get('parent_validation')),None)
    last=None
    if previous:
        t=previous.get('training') or {}
        last=t.get('selected',previous['parent_validation'])
    result['validation_metric_change']=None if not last or metric not in last else float(metrics[metric]-last[metric])
    # Cross-projection changes are warnings, not a controlled drift estimate.
    result['metric_change_scope']='different_public_projections_possible'
    alarm=False
    if last:
        if key=='A':alarm=metrics['accuracy']<last.get('accuracy',metrics['accuracy'])-.01 or metrics['macro_f1']<last.get('macro_f1',metrics['macro_f1'])-.02
        else:alarm=metrics[metric]>last.get(metric,metrics[metric])*1.03
        if key=='C' and last.get('nasa_score') is not None:
            n=(previous.get('projection') or {}).get('validation_rows',len(v))
            alarm=alarm or metrics['nasa_score']/len(v)>last['nasa_score']/max(n,1)*1.25
    result['response_risk_increased']=bool(alarm)
    result['projection_regime_changed']=bool(previous and previous.get('diagnosis',{}).get('projection_signature')
        and not similar_projection(result,previous['diagnosis']))
    result['diagnosis']='response_risk' if alarm else 'temporal_shift' if result['projection_regime_changed'] else 'feature_shift' if result['shifted_feature_fraction']>.1 else 'stable_features'
    return result


def enrich(key, assessment, history, diagnosis, model):
    from recovery_policy import trials
    history=trials(history)
    scores={};budgets={};suppressed=[];similar_failures=[]
    metric='accuracy' if key=='A' else 'mae' if key=='B' else 'rmse'
    mature=key=='C' and model.meta.get('source_compensation') is not None
    for family in assessment['eligible_routes']:
        records=[r for r in history if r.get('family')==family and isinstance(r.get('training'),dict)
                 and r['training'].get('epochs',0)>0
                 and (not diagnosis.get('projection_signature') or similar_projection(diagnosis,r.get('diagnosis',{})))]
        useful=[];failures=0;costs=[];exact_partial=0;near_failures=0
        for r in records:
            t=r['training'];before=t.get('parent',{}).get(metric);after=t.get('selected',{}).get(metric)
            seconds=t.get('total_seconds',t.get('seconds',0))
            if type(seconds) in (int,float) and math.isfinite(seconds) and seconds>0:costs.append(seconds)
            if before is None or after is None:continue
            gain=(after-before) if key=='A' else (before-after)
            useful.append(max(0.,gain)/max(abs(before),1e-6)/max(seconds,1.))
            failures+=int(not t.get('best_epoch'))
            if (not t.get('best_epoch') and r.get('parent_sha256')==assessment['parent_sha256']
                and r.get('projection')==assessment['projection']
                and r.get('plan_sha256')==assessment['plan_sha256'].get(family)):
                exact_partial+=1
            if (not t.get('best_epoch') and r.get('parent_sha256')==assessment['parent_sha256']
                and r.get('plan_sha256')==assessment['plan_sha256'].get(family)
                and similar_projection(diagnosis,r.get('diagnosis',{}))):near_failures+=1
        # A timed-out trial is not a completed search. Two failed bounded probes
        # on identical inputs are sufficient to defer it until inputs change.
        if exact_partial>=2:suppressed.append(family)
        if near_failures>=2 and not diagnosis.get('response_risk_increased',False):
            if family not in suppressed:suppressed.append(family)
            similar_failures.append(family)
        scores[family]={'trials':len(records),'failures':failures,
                        'gain_per_second':float(np.mean(useful)) if useful else 0.,
                        'observed_seconds':float(np.median(costs)) if costs else None}
        limit=60. if mature else 600.
        if records and failures==len(records):limit=min(limit,60. if mature else 90. if key=='C' else 180.)
        budgets[family]=min(limit,assessment['training_seconds_available'])
    failures_here=[r for r in history if r.get('parent_sha256')==assessment['parent_sha256']
        and r.get('projection')==assessment['projection'] and isinstance(r.get('training'),dict)
        and r['training'].get('epochs',0)>0 and not r['training'].get('best_epoch')
        and r['training'].get('search_complete')]
    exhausted=len(failures_here)>=2 and sum(r['training']['epochs'] for r in failures_here)>=12
    if exhausted:
        suppressed.extend(f for f in assessment['eligible_routes'] if f!='sensor_recalibration'
            and f not in assessment.get('required_prerequisites',[]) and f not in suppressed)
    assessment['bounded_no_gain_budget_exhausted']=exhausted
    original=list(assessment['eligible_routes'])
    # Keep exploration reachable, then use measured improvement per CPU second.
    ranked=sorted((f for f in original if f not in suppressed),key=lambda f:(
        0 if key=='C' and f=='inactive_source_adapter' else 1,
        0 if key=='C' and f=='conditional_memory' else 1,
        0 if f=='sensor_recalibration' else 1,
        # Give a newly reachable source envelope one bounded measurement before
        # repeatedly refining an already measured risk branch. Promotion and
        # failed-probe suppression still use the existing parent safeguards.
        0 if key=='B' and f=='source_risk_envelope' and scores[f]['trials']==0 else 1,
        scores[f]['failures']/max(1,scores[f]['trials']),
        -scores[f]['gain_per_second'],original.index(f)))
    assessment.update(eligible_routes=ranked,route_evidence=scores,route_seconds=budgets,
                      deferred_failed_probes=suppressed,deferred_similar_failures=similar_failures,diagnosis=diagnosis,
                      retain_allowed=assessment['retain_allowed'] or not ranked)
    if not ranked:assessment['status']='routes_completed_or_bounded_failures_deferred'
    return assessment


def compact_context(context):
    """Small exact route catalogue; no raw rows, nested receipts or verbose history."""
    result={k:context[k] for k in ('dataset','round','parent_validation','rule') if k in context}
    policy=context.get('continuation_policy') or {}
    offered=policy.get('eligible_routes',list(context['plans']))
    result['plans']={name:{k:v for k,v in context['plans'][name].items() if k in (
        'learning_rate','max_epochs','min_epochs','fusion_anchor','features','strategy',
        'followup_if_improved','source_views','advance_ramp_branches','structural_prerequisite',
        'source_positive_ratio_guard','source_distribution','source_residual')}
        for name in offered}
    if policy:
        result['continuation_policy']={k:policy[k] for k in ('eligible_routes','retain_allowed','status','route_seconds','deferred_similar_failures') if k in policy}
        result['continuation_policy']['diagnosis']={k:v for k,v in policy.get('diagnosis',{}).items() if k in (
            'diagnosis','feature_shift_mean','shifted_feature_fraction','validation_metric_change','response_risk_increased','projection_regime_changed')}
        result['continuation_policy']['route_evidence']={name:{k:v for k,v in policy.get('route_evidence',{}).get(name,{}).items() if k in ('trials','failures','gain_per_second')} for name in offered}
        if 'source_risk_envelope' in result['plans']:
            result['plans']['source_risk_envelope']['input_update']='Fit a source-only confidence gate at zero initial effect, then ramp it during inherited Adam training. Correct only confident overpredictions; retain all parent metric guards.'
            result['continuation_policy']['recommended_first_probe']='source_risk_envelope'
        if context.get('dataset')=='A' and policy.get('required_prerequisites'):
            result['continuation_policy']['required_prerequisites']=policy['required_prerequisites']
            result['continuation_policy']['prerequisite_rule']='Measure this missing prerequisite once before optional refinement. All parent-relative promotion guards remain mandatory; a failed probe retains the parent.'
        if 'risk_kernel_refine' in result['plans']:
            result['plans']['risk_kernel_refine']['input_update']='Refit existing residual coefficients on source labels after inherited risk correction; tiny learning_rate applies only to backbone.'
        if 'condition_capacity' in result['plans'] and len(result['plans'])==1:
            result['continuation_policy']['recommended_first_probe']='condition_capacity'
        if 'conditional_memory' in result['plans']:
            result['plans']['conditional_memory']['input_update']='Current source quantiles fit a bounded affine map; select up to two pointwise condition memories using current validation. Preserve backbone and Adam. No raw historical rows retained.'
            result['continuation_policy']['recommended_first_probe']='conditional_memory'
        if 'sensor_recalibration' in result['plans']:
            result['plans']['sensor_recalibration'].update(strategy='source_only_affine_recalibration_then_inherited_adam',input_update='Correct matched-source gain/offset before ordinary gradient routes; learning_rate controls only backbone.')
            if context.get('dataset')=='B':
                result['plans']['sensor_recalibration']['bounded_backtracking']='If full calibration fails original guards, try half then quarter steps from the same parent, stopping at first success, within the same total budget.'
            result['continuation_policy']['recommended_first_probe']='conditional_memory' if 'conditional_memory' in result['plans'] else 'sensor_recalibration'
        if context.get('dataset')=='C' and result['plans'].get('inactive_source_adapter',{}).get('_noise_adapter'):
            result['continuation_policy']['recommended_first_probe']='inactive_source_adapter'
            result['plans']['inactive_source_adapter']['input_update']='Current training inputs show broad invalid constant sensors; test the bounded noise residual before affine recalibration, retaining every promotion guard.'
    result['previous_experiments']=[{k:r.get(k) for k in ('round','family')} for r in context.get('previous_experiments',[])]
    diagnostics=context.get('parent_diagnostics',{})
    if 'per_class_recall' in diagnostics:
        result['parent_diagnostics']={k:diagnostics[k] for k in ('classes','support','per_class_recall')}
    elif diagnostics:
        result['parent_diagnostics']={k:diagnostics[k] for k in ('bias','life_ranges') if k in diagnostics}
    def rounded(value):
        if isinstance(value,float):return float(f'{value:.6g}')
        if isinstance(value,dict):return {k:rounded(v) for k,v in value.items()}
        if isinstance(value,list):return [rounded(v) for v in value]
        return value
    return rounded(result)
