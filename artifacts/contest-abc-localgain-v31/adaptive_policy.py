"""Public-data diagnosis, measured route utility and bounded experiment allocation.

No hidden metrics enter this module. History only transfers ranking evidence;
exact parent/data/plan identity is required for suppressing exhausted probes.
"""
import math
import numpy as np


def diagnose(key, training, validation, metrics, history):
    x=np.asarray(training['x']);v=np.asarray(validation['x'])
    scale=np.maximum(x.std(0),1e-6)
    shift=np.abs(v.mean(0)-x.mean(0))/scale
    result={'feature_shift_mean':float(np.mean(np.minimum(shift,100))),
            'feature_shift_max':float(np.max(np.minimum(shift,100))),
            'shifted_feature_fraction':float(np.mean(shift>1)),
            'train_rows':len(x),'validation_rows':len(v)}
    metric='accuracy' if key=='A' else 'mae' if key=='B' else 'rmse'
    previous=next((r.get('parent_validation',{}).get(metric) for r in reversed(history)
                   if r.get('parent_validation',{}).get(metric) is not None),None)
    result['validation_metric_change']=None if previous is None else float(metrics[metric]-previous)
    result['diagnosis']='feature_shift' if result['shifted_feature_fraction']>.1 else 'stable_features'
    return result


def enrich(key, assessment, history, diagnosis, model):
    scores={};budgets={};suppressed=[]
    metric='accuracy' if key=='A' else 'mae' if key=='B' else 'rmse'
    mature=key=='C' and model.meta.get('source_compensation') is not None
    for family in assessment['eligible_routes']:
        records=[r for r in history if r.get('family')==family and isinstance(r.get('training'),dict)
                 and r['training'].get('epochs',0)>0]
        useful=[];failures=0;costs=[];exact_partial=0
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
        # A timed-out trial is not a completed search. Two failed bounded probes
        # on identical inputs are sufficient to defer it until inputs change.
        if exact_partial>=2:suppressed.append(family)
        scores[family]={'trials':len(records),'failures':failures,
                        'gain_per_second':float(np.mean(useful)) if useful else 0.,
                        'observed_seconds':float(np.median(costs)) if costs else None}
        limit=120. if mature else 600.
        if records and failures==len(records):limit=min(limit,90. if key=='C' else 180.)
        budgets[family]=min(limit,assessment['training_seconds_available'])
    original=list(assessment['eligible_routes'])
    # Keep exploration reachable, then use measured improvement per CPU second.
    ranked=sorted((f for f in original if f not in suppressed),key=lambda f:(
        scores[f]['failures']/max(1,scores[f]['trials']),
        -scores[f]['gain_per_second'],original.index(f)))
    assessment.update(eligible_routes=ranked,route_evidence=scores,route_seconds=budgets,
                      deferred_failed_probes=suppressed,diagnosis=diagnosis,
                      retain_allowed=assessment['retain_allowed'] or not ranked)
    if not ranked:assessment['status']='routes_completed_or_bounded_failures_deferred'
    return assessment


def compact_context(context):
    """Keep model input proportional to the route catalogue, not nested receipts."""
    result={k:context[k] for k in ('dataset','round','parent_validation','rule','parent_diagnostics') if k in context}
    result['plans']={name:{k:v for k,v in plan.items() if k in (
        'learning_rate','max_epochs','min_epochs','fusion_anchor','features','strategy','source_views','advance_ramp_branches',
        'source_compensation','source_gas_pairs','source_spectral_mix','source_energy_correction','residual_branch')}
        for name,plan in context['plans'].items()}
    p=context.get('continuation_policy')
    if p:result['continuation_policy']={k:p[k] for k in (
        'eligible_routes','retain_allowed','status','projection_changed','diagnosis',
        'route_evidence','route_seconds','deferred_failed_probes') if k in p}
    result['previous_experiments']=[{k:r.get(k) for k in ('round','family','decision')} for r in context.get('previous_experiments',[])]
    return result
