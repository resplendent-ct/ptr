"""Current training-label residual for broad, supported C sensor noise.

Conditional geometry is fitted from current training inputs. A numeric query
must violate a majority of source-constant sensors and lie inside the fitted
noise support. No request identity, batch statistic or prediction is retained.
"""
import copy,hashlib,time
import numpy as np
from numeric_runtime import array
import source_quantile_trees as trees


def geometry(model,x):
    from source_baseline_recovery import analyze
    labels,z,*_=analyze(model,x);mean=[];std=[]
    for k in range(6):
        q=z[labels==k]
        if len(q)<32:raise ValueError('Insufficient noise condition coverage')
        mean.append(q.mean(0));std.append(np.maximum(q.std(0),1e-4))
    state=dict(mean=np.asarray(mean).tolist(),std=np.asarray(std).tolist())
    _,energy,maximum,_=inputs(model,x,state)
    state.update(energy_low=float(np.quantile(energy,.05)),energy_high=float(np.quantile(energy,.999)),maximum=float(np.quantile(maximum,.999)))
    return state


def inputs(model,x,state):
    from condition_calibration import labels as condition_labels
    from c_rmse_consistency import active
    condition=model.meta['source_support_guard']['condition']
    labels=condition_labels(x,condition)
    z=(x[:,condition['sensor_indices']]-array(condition['sensor_mean'])[labels])/array(condition['sensor_scale'])[labels]
    u=(z-array(state['mean'])[labels])/array(state['std'])[labels]
    constant=array(model.meta['source_baseline_recovery']['constant_mask'],dtype=bool)[labels]
    residual=np.where(constant,u,0.)
    energy=np.sum(residual*residual,1)/np.maximum(constant.sum(1),1)
    maximum=np.max(abs(u),1)
    # A majority of invalid constant sensors necessarily includes at least one,
    # which already implies the strong-support flag. No distance is needed.
    broad=active(model,x,analysis=(labels,))
    return np.c_[np.clip(u,-10,10),np.eye(6)[labels]],energy,maximum,broad


def features(model,x,p,state):
    f,energy,maximum,broad=inputs(model,x,state)
    use=broad&(energy>=state['energy_low'])&(energy<=state['energy_high'])&(maximum<=state['maximum'])
    return np.c_[f,p/100.],use


def combine(model,x,p,state):
    if not state['amount']:return p
    f,use=features(model,x,p,state)
    if not np.any(use):return p
    q=p.copy();q[use]=p[use]+state['amount']*np.maximum(trees.predict_values(f[use],state['forest'],array(state['values'])),0.)
    return q


def validate(model,state):
    required={'version','mean','std','energy_low','energy_high','maximum','forest','values','amount','rows','seed','boosting_iterations','input_features','target','source_sha256'}
    if set(state)!=required or state['version']!=2 or state['seed']!=640217 or state['boosting_iterations']!=96 or state['input_features']!=28 or state['target']!='current_source_label_nonnegative_median_residual':raise ValueError('Invalid C noise adapter schema')
    for name in ('mean','std'):
        a=np.asarray(state[name])
        if a.shape!=(6,21) or not np.isfinite(a).all() or (name=='std' and np.any(a<1e-4)):raise ValueError('Invalid C noise geometry')
    if not np.isfinite([state['energy_low'],state['energy_high'],state['maximum']]).all() or not 0<=state['energy_low']<state['energy_high'] or state['maximum']<=0:raise ValueError('Invalid C noise support')
    if type(state['rows']) is not int or state['rows']<512 or state['amount'] not in (0.,.25,.5,.75):raise ValueError('Invalid C noise strength')
    digest=state['source_sha256']
    if not isinstance(digest,str) or len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest):raise ValueError('Invalid C noise fit proof')
    forest=state['forest']
    if len(forest['roots'])!=96:raise ValueError('Invalid C noise tree count')
    checked=dict(forest,version=1,steps=0,ramp_epochs=8,maximum=.5,strength=0.,quantile=.5,fit_rows=state['rows'],fit_seed=state['seed'],optimizer='source_histogram_quantile_v1')
    trees.validate(checked,28,np.asarray(state['values'],dtype=float),max_nodes=1248)


def offer(key,model,plans,training):
    state=model.meta.get('input_alignment') or {}
    if key!='C' or state.get('inactive_adapter') or not state.get('identity_model') or not model.meta.get('source_score_expert') or len(training['y'])<512:return plans
    from stage_recovery import route_indices
    from c_rmse_consistency import active
    if np.mean(active(model,training['x']))<.8 or np.mean(route_indices(model,training['x'])<0)<.8:return plans
    plan=dict(_noise_adapter=True,hidden=model.meta['hidden'],learning_rate=.1,max_epochs=96,min_epochs=96,patience=1,input_dropout=0.,strategy='current_label_residual_with_majority_constant_noise_support')
    return {'inactive_source_adapter':plan,**plans}


def execute(model,training,validation,plan,directory,seconds,*,measure,improves,write_json):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from threadpoolctl import threadpool_limits
    from stage_recovery import route_indices
    from source_score_expert import parameter_footprint
    started=time.monotonic();before=measure('C',model,validation);state=geometry(model,training['x'])
    p=model.predict(training['x']);f,_,_,_=inputs(model,training['x'],state);f=np.c_[f,p/100.]
    with threadpool_limits(limits=1):
        estimator=HistGradientBoostingRegressor(loss='absolute_error',max_iter=96,max_leaf_nodes=7,max_bins=63,min_samples_leaf=60,l2_regularization=200.,learning_rate=.1,early_stopping=False,random_state=640217).fit(f,training['y']-p)
    forest,values=trees.export(estimator)
    np.testing.assert_allclose(trees.predict_values(f[:1024],forest,values),estimator.predict(f[:1024]),rtol=1e-10,atol=1e-9)
    state.update(version=2,forest=forest,values=values.tolist(),amount=0.,rows=len(p),seed=640217,boosting_iterations=96,input_features=28,target='current_source_label_nonnegative_median_residual',source_sha256=hashlib.sha256(training['x'].tobytes()+training['y'].tobytes()).hexdigest())
    candidate=copy.deepcopy(model);candidate.meta['input_alignment']['inactive_adapter']=state;candidate.validate()
    x=validation['x'];y=validation['y'];base=model.predict(x);f,use=features(model,x,base,state);use &= route_indices(model,x)<0
    residual=np.where(use,np.maximum(trees.predict_values(f,forest,values),0.),0.);short=y<=30
    def tail(pred):return dict(rmse=float(np.sqrt(np.mean((pred[short]-y[short])**2))),mae=float(np.mean(abs(pred[short]-y[short])))) if np.any(short) else {}
    parent_tail=tail(base);selected=before;best=0.;choices=[];count=parameter_footprint(candidate,candidate.meta['input_alignment'])
    for amount in (.25,.5,.75):
        state['amount']=amount;value=measure('C',candidate,validation);pred=np.maximum(0,base+amount*residual);short_metrics=tail(pred)
        allowed=count<=99936 and all(short_metrics[k]<=parent_tail[k]+1e-9 for k in parent_tail) and improves('C',value,before,plan)
        choices.append(dict(amount=amount,metrics=value,short=short_metrics,allowed=bool(allowed)))
        if allowed and value['rmse']<selected['rmse']:selected=value;best=amount
    state['amount']=best
    if best:candidate.validate();candidate.save(directory/'checkpoint.npz')
    elapsed=time.monotonic()-started
    result=dict(parent=before,selected=selected,best_epoch=96 if best else 0,epochs=96,trace=[dict(epoch=96,validation=selected)],seconds=elapsed,total_seconds=elapsed,preparation_seconds=0.,budget_seconds=seconds,search_complete=True,migration_max_delta=0.,optimizer_preserved=True,nasa_guard_enforced=False,source_noise_adapter=dict(training_algorithm='histogram_gradient_boosting',actual_boosting_iterations=96,inherited_optimizer_steps_added=0,source_rows=len(p),total_parameters_including_geometry=count,source_sha256=state['source_sha256'],strength_choices=choices,selected_strength=best,short_parent=parent_tail))
    write_json(directory/'training.json',result);return result
