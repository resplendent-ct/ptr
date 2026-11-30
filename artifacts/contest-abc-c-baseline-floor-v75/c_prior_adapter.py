"""Current-noise fitting for a source-trained conditional posterior predictor."""
import copy,hashlib,time
import numpy as np
import c_noise_adapter as noise
from c_noise_prior import restore
TAUS=(.01,.02,.03,.05,.08)


def combine(model,x,p,state):
    _,use=noise.features(model,x,p,state)
    if not state['amount'] or not np.any(use):return p
    ix=np.flatnonzero(use);fixed,distance=restore(model,x[ix],state['tau']);accepted=distance<=state['support_limit']
    if not np.any(accepted):return p
    from stage_recovery import reference_model
    ref=reference_model(model,model.meta['input_alignment']['identity_model'])
    if state.get('posterior_components')==4:
        from c_noise_prior import expectation
        target=expectation(model,x[ix[accepted]],state['tau'],ref)
    else:target=ref.predict(fixed[accepted])
    selected=ix[accepted];out=p.copy();out[selected]+=state['amount']*(target-p[selected]);return np.maximum(out,0.)


def validate(model,state):
    fields={'version','mean','std','energy_low','energy_high','maximum','tau','support_limit','support_quantile','amount','rows','source_sha256','target'}
    if 'posterior_components' in state:
        fields.add('posterior_components')
        if type(state['posterior_components']) is not int or state['posterior_components'] not in (1,4):raise ValueError('Invalid posterior component count')
    if set(state)!=fields or state['version']!=3 or not model.meta.get('c_noise_prior') or state['target']!='source_conditional_posterior' or state['support_quantile']!=.99:raise ValueError('Invalid C posterior adapter')
    for name in ('mean','std'):
        a=np.asarray(state[name])
        if a.shape!=(6,21) or not np.isfinite(a).all() or (name=='std' and np.any(a<1e-4)):raise ValueError('Invalid posterior noise geometry')
    if not np.isfinite([state['energy_low'],state['energy_high'],state['maximum'],state['support_limit']]).all() or not 0<=state['energy_low']<state['energy_high'] or min(state['maximum'],state['support_limit'])<=0:raise ValueError('Invalid posterior support')
    if state['tau'] not in TAUS or state['amount'] not in (0.,.25,.5,.75) or type(state['rows']) is not int or state['rows']<512:raise ValueError('Invalid posterior noise fit')
    digest=state['source_sha256']
    if not isinstance(digest,str) or len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest):raise ValueError('Invalid posterior fit proof')


def offer(key,model,plans,training):
    if not model.meta.get('c_noise_prior'):return noise.offer(key,model,plans,training)
    state=model.meta.get('input_alignment') or {}
    if key!='C' or state.get('inactive_adapter') or not state.get('identity_model') or len(training['y'])<512:return plans
    from stage_recovery import route_indices
    from c_rmse_consistency import active
    if np.mean(active(model,training['x']))<.8 or np.mean(route_indices(model,training['x'])<0)<.8:return plans
    return {'inactive_source_adapter':dict(_prior_adapter=True,hidden=model.meta['hidden'],learning_rate=0.,max_epochs=1,min_epochs=1,patience=1,input_dropout=0.,strategy='current_noise_moment_fit_and_source_posterior_selection'),**plans}


def execute(model,training,validation,plan,directory,seconds,*,measure,improves,write_json):
    from stage_recovery import route_indices,reference_model
    from source_score_expert import parameter_footprint
    started=time.monotonic();before=measure('C',model,validation);state=noise.geometry(model,training['x']);state.update(version=3,tau=.03,support_limit=1.,support_quantile=.99,amount=0.,rows=len(training['y']),source_sha256=hashlib.sha256(training['x'].tobytes()).hexdigest(),target='source_conditional_posterior')
    x=validation['x'];y=validation['y'];p=model.predict(x);short=y<=30;_,eligible=noise.features(model,x,p,state);eligible &= route_indices(model,x)<0
    def metrics(q):return dict(rmse=float(np.sqrt(np.mean((q-y)**2))),mae=float(np.mean(abs(q-y))))
    def tail(q):return dict(rmse=float(np.sqrt(np.mean((q[short]-y[short])**2))),mae=float(np.mean(abs(q[short]-y[short])))) if np.any(short) else {}
    parent_tail=tail(p);ref=reference_model(model,model.meta['input_alignment']['identity_model']);candidate=copy.deepcopy(model);candidate.meta['input_alignment']['inactive_adapter']=state;count=parameter_footprint(candidate,candidate.meta['input_alignment']);choices=[];selected=before;chosen=None
    for tau in TAUS:
        _,distance=restore(model,training['x'],tau);limit=float(np.quantile(distance,.99));fixed,distance=restore(model,x,tau);use=eligible&(distance<=limit)
        for components in (1,4):
            if components==1:target=ref.predict(fixed)
            else:
                from c_noise_prior import expectation
                target=expectation(model,x,tau,ref)
            delta=np.where(use,target-p,0.)
            for amount in (.25,.5,.75):
                pred=np.maximum(0,p+amount*delta);value=metrics(pred);short_metrics=tail(pred);allowed=count<=99936 and improves('C',value,before,plan)
                choices.append(dict(tau=tau,components=components,amount=amount,support_limit=limit,metrics=value,short=short_metrics,allowed=bool(allowed)))
                if allowed and value['rmse']<selected['rmse']:selected=value;chosen=(tau,amount,limit,components)
    if chosen:
        state.update(tau=chosen[0],amount=chosen[1],support_limit=chosen[2],posterior_components=chosen[3]);candidate.validate();actual=measure('C',candidate,validation)
        for k,v in selected.items():np.testing.assert_allclose(actual[k],v,rtol=1e-10,atol=1e-9)
        selected=actual;candidate.save(directory/'checkpoint.npz')
    elapsed=time.monotonic()-started
    result=dict(parent=before,selected=selected,best_epoch=1 if chosen else 0,epochs=1,trace=[dict(epoch=1,validation=selected)],seconds=elapsed,total_seconds=elapsed,preparation_seconds=0.,budget_seconds=seconds,search_complete=True,migration_max_delta=0.,optimizer_preserved=True,nasa_guard_enforced=False,source_posterior_adapter=dict(training_algorithm='current_noise_moment_and_support_fit',source_condition_moment_fits=6,source_distance_quantile_fits=len(TAUS),inherited_optimizer_steps_added=0,source_rows=len(training['y']),source_sha256=state['source_sha256'],parameter_count=count,choices=choices,selected=chosen,short_parent=parent_tail))
    write_json(directory/'training.json',result);return result
