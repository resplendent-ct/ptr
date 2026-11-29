"""Source-fitted residual trees for a previously frozen inactive C route.

Only numeric per-query density chooses the adapter. Training labels fit trees;
public validation chooses a bounded strength under the original host guard.
The inherited model and optimizer remain intact. No fictitious Adam steps.
"""
import copy,time,math,hashlib
import numpy as np
from numeric_runtime import array
import source_quantile_trees as trees


def state_of(model):return (model.meta.get('input_alignment') or {}).get('inactive_adapter')


def geometry(model,x):
    from source_support_guard import analyze
    labels,z,_,_=analyze(model,x);mu=[];var=[]
    for k in range(6):
        q=z[labels==k]
        if len(q)<32:raise ValueError('Insufficient current condition coverage')
        mu.append(q.mean(0));var.append(np.maximum(q.var(0),1e-4))
    covariance=np.linalg.inv(array(model.meta['source_support_guard']['precision']))
    mu=np.asarray(mu);var=np.asarray(var)
    normalized=np.abs((z-mu[labels])/np.sqrt(var[labels]))
    maximum=normalized.max(1)
    return dict(mean=mu.tolist(),variance=var.tolist(),
        reference_variance=np.diagonal(covariance,axis1=1,axis2=2).tolist(),
        support_max=[float(np.quantile(maximum[labels==k],.999)) for k in range(6)])


def inputs_and_gate(model,x,state):
    from source_support_guard import analyze
    labels,z,distance,_=analyze(model,x);mean=array(state['mean'])[labels];var=array(state['variance'])[labels]
    current=np.sum((z-mean)**2/var+np.log(var),axis=1)
    precision=array(model.meta['source_support_guard']['precision']);logdet=np.linalg.slogdet(precision)[1]
    reference=distance-logdet[labels]
    # A broad noisy sensor pattern must corroborate the density ratio. A lone
    # clean outlier must not turn on a correction trained for broad corruption.
    broad=np.sum(np.abs(z)>8*np.sqrt(array(state['reference_variance'])[labels]),axis=1)>=3
    gate=(current+4.<reference)&broad
    if 'support_max' in state:
        maximum=np.max(np.abs((z-mean)/np.sqrt(var)),axis=1)
        gate &= maximum<=array(state['support_max'])[labels]
    f=np.c_[np.clip((z-mean)/np.sqrt(var),-10,10),np.eye(6)[labels]]
    return f,gate


def features(model,x,p,state):
    from stage_recovery import reference_without_expert
    from source_score_expert import reference
    plain=reference_without_expert(model,model.meta['input_alignment']);old=plain._predict_native(x)
    raw=reference('C',model,x);f,gate=inputs_and_gate(model,x,state)
    return np.c_[f,p/100.,old/100.,raw/100.],gate


def combine(model,x,p):
    state=state_of(model)
    if state is None or not state['amount']:return p
    if state.get('version')==3:
        from c_prior_adapter import combine as posterior_combine
        return posterior_combine(model,x,p,state)
    if state.get('version')==2:
        from c_noise_adapter import combine as noise_combine
        return noise_combine(model,x,p,state)
    f,gate=features(model,x,p,state)
    if not np.any(gate):return p
    out=p.copy();out[gate]=np.maximum(0,p[gate]+state['amount']*trees.predict_values(f[gate],state['forest'],array(state['values'])))
    return out


def validate(model):
    state=state_of(model)
    if state is None:return
    if state.get('version')==3:
        from c_prior_adapter import validate as validate_posterior
        return validate_posterior(model,state)
    if state.get('version')==2:
        from c_noise_adapter import validate as validate_noise
        return validate_noise(model,state)
    required={'version','mean','variance','reference_variance','forest','values','amount','rows','seed','boosting_iterations','input_features','target'}
    if 'support_max' in state:
        required.add('support_max');limit=np.asarray(state['support_max'])
        if limit.shape!=(6,) or not np.isfinite(limit).all() or np.any(limit<=0):raise ValueError('Invalid adapter support')
    if set(state)!=required or state['version']!=1 or not model.meta.get('source_support_guard') or state['seed']!=610701 or state['boosting_iterations'] not in (96,144) or state['input_features']!=30 or state['target']!='current_source_label_residual':raise ValueError('Invalid inactive adapter')
    for name in ('mean','variance','reference_variance'):
        q=np.asarray(state[name]);
        if q.shape!=(6,21) or not np.isfinite(q).all() or ('variance' in name and np.any(q<1e-4)):raise ValueError('Invalid inactive density')
    if type(state['rows']) is not int or state['rows']<512 or state['amount'] not in (0.,.25,.5,.75,1.):raise ValueError('Invalid adapter strength or rows')
    f=state['forest'];checked=dict(f,version=1,steps=0,ramp_epochs=8,maximum=.5,strength=0.,quantile=.5,fit_rows=state['rows'],fit_seed=state['seed'],optimizer='source_histogram_quantile_v1')
    if len(f['roots'])!=state['boosting_iterations']:raise ValueError('Invalid adapter tree count')
    trees.validate(checked,30,np.asarray(state['values'],dtype=float),max_nodes=4176)


def offer(key,model,plans,training):
    if key!='C' or state_of(model) is not None or not model.meta.get('input_alignment',{}).get('identity_model') or not model.meta.get('source_score_expert') or len(training['y'])<512:return plans
    from stage_recovery import route_indices
    if np.mean(route_indices(model,training['x'])<0)<.8:return plans
    g=geometry(model,training['x']);_,gate=inputs_and_gate(model,training['x'],g)
    if np.mean(gate)<.8:return plans
    plan=dict(_inactive_adapter=True,hidden=model.meta['hidden'],learning_rate=.15,max_epochs=144,min_epochs=144,patience=1,input_dropout=0.,strategy='source_gradient_boosted_residual_for_inactive_route')
    return {'inactive_source_adapter':plan,**plans}


def execute(model,training,validation,plan,directory,seconds,*,measure,improves,write_json):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from threadpoolctl import threadpool_limits
    from stage_recovery import route_indices
    started=time.monotonic();before=measure('C',model,validation);candidate=copy.deepcopy(model)
    state=geometry(model,training['x']);p=model.predict(training['x']);f,gate=features(model,training['x'],p,state);use=gate&(route_indices(model,training['x'])<0)
    if sum(use)<512:raise ValueError('Insufficient inactive adaptation rows')
    with threadpool_limits(limits=1):
        estimator=HistGradientBoostingRegressor(max_iter=144,max_leaf_nodes=15,max_bins=63,min_samples_leaf=60,l2_regularization=200,learning_rate=.15,early_stopping=False,random_state=610701).fit(f[use],training['y'][use]-p[use])
    forest,values=trees.export(estimator)
    np.testing.assert_allclose(trees.predict_values(f[use][:1024],forest,values),estimator.predict(f[use][:1024]),rtol=1e-10,atol=1e-9)
    state.update(version=1,forest=forest,values=values.tolist(),amount=0.,rows=int(sum(use)),seed=610701,boosting_iterations=144,input_features=30,target='current_source_label_residual')
    candidate.meta['input_alignment']['inactive_adapter']=state;candidate.validate()
    np.testing.assert_array_equal(candidate.predict(validation['x']),model.predict(validation['x']))
    selected=before;best=0.;choices=[]
    for amount in (.25,.5):
        state['amount']=amount;value=measure('C',candidate,validation);allowed=improves('C',value,before,plan)
        choices.append(dict(amount=amount,metrics=value,allowed=bool(allowed)))
        if allowed and value['rmse']<selected['rmse']:selected=value;best=amount
    state['amount']=best
    from source_score_expert import parameter_footprint
    count=parameter_footprint(candidate,candidate.meta['input_alignment'])
    if count>99936:best=0.;selected=before;state['amount']=0.
    if best:candidate.validate();candidate.save(directory/'checkpoint.npz')
    elapsed=time.monotonic()-started
    result=dict(parent=before,selected=selected,best_epoch=144 if best else 0,epochs=144,trace=[dict(epoch=144,validation=selected)],seconds=elapsed,total_seconds=elapsed,preparation_seconds=0.,budget_seconds=seconds,search_complete=True,migration_max_delta=0.,optimizer_preserved=True,nasa_guard_enforced=False,
        source_inactive_adapter=dict(training_algorithm='histogram_gradient_boosting',actual_boosting_iterations=144,inherited_optimizer_steps_added=0,source_rows=int(sum(use)),total_parameters_including_geometry=count,source_sha256=hashlib.sha256(training['x'].tobytes()+training['y'].tobytes()).hexdigest(),strength_choices=choices,selected_strength=best))
    write_json(directory/'training.json',result);return result
