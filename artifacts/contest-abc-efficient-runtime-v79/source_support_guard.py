"""C source-support guard with an inherited, immutable reference predictor.

Fit geometry on current source inputs only. Inference decides per numeric query,
without IDs, batch statistics, validation labels or stage context. Observations
outside the source operating-condition support use the inherited reference.
"""
import math
import numpy as np
from numeric_runtime import array
from harness_c_v6.features import fit_conditions, distances, validate_state

NAMES=tuple('c_support_'+n for n in ('w1','b1','w2','b2','mean','scale'))


def initialize(model,x,y):
    if model.meta.get('source_support_guard'):return
    if model.meta.get('feature_transform') or model.meta.get('input_alignment') or x.shape[1]!=24 or model.meta['task']!='regression':
        raise ValueError('Support reference must be the inherited plain C parent')
    state=fit_conditions(x,model.meta['paths'])
    si=state['setting_indices'];vi=state['sensor_indices']
    z=(x[:,si]-state['setting_mean'])/state['setting_scale']
    labels=distances(z,np.asarray(state['centers'])).argmin(1)
    scale=np.maximum(np.asarray(state['sensor_scale']),np.maximum(x[:,vi].std(0)*1e-4,1e-7)[None,:])
    state['sensor_scale']=scale.tolist();means=np.asarray(state['sensor_mean']);precision=[];bounds=[]
    for c in range(6):
        local=(x[labels==c][:,vi]-means[c])/scale[c]
        if len(local)<32:raise ValueError('Insufficient source operating-condition coverage')
        cov=local.T@local/len(local)+np.eye(len(vi))*1e-4
        pr=np.linalg.inv(cov);pr=(pr+pr.T)*.5
        d=np.maximum(0.,np.sum((local@pr)*local,axis=1))
        precision.append(pr);bounds.append(max(float(np.quantile(d,.995))*.5,1e-6))
    if len(y)!=len(x) or not np.isfinite(y).all():raise ValueError('Invalid source support targets')
    model.meta['source_support_guard']=dict(version=2,condition=state,precision=np.asarray(precision).tolist(),
        bounds=bounds,fit_rows=len(x),quantile=.995,ridge=1e-4,hidden=model.meta['hidden'],
        bound_ratio=.5,cap_quantile=.95,cap=max(float(np.quantile(y,.95)),1.),steps=0,ramp_epochs=8,
        target_mean=model.meta['target_mean'],target_scale=model.meta['target_scale'])
    for n in ('w1','b1','w2','b2','mean','scale'):
        value=(getattr(model,n) if n in ('mean','scale') else model.params[n]).copy()
        key='c_support_'+n;model.params[key]=value;model.first[key]=np.zeros_like(value);model.second[key]=np.zeros_like(value)
    model.meta['parameter_count']=sum(v.size for v in model.params.values());model.validate()


def validate(model):
    s=model.meta['source_support_guard']
    required={'version','condition','precision','bounds','fit_rows','quantile','ridge','hidden','target_mean','target_scale','bound_ratio','cap_quantile','cap','steps','ramp_epochs'}
    if not isinstance(s,dict) or set(s)!=required or s['version']!=2 or model.meta['task']!='regression' or len(model.meta.get('raw_paths',model.meta['paths']))!=24:
        raise ValueError('Invalid support guard schema')
    if type(s['hidden']) is not int or not 1<=s['hidden']<=128 or type(s['fit_rows']) is not int or s['fit_rows']<192:
        raise ValueError('Invalid support reference dimensions')
    if s['quantile']!=.995 or s['ridge']!=1e-4 or not math.isfinite(s['target_mean']) or not math.isfinite(s['target_scale']) or s['target_scale']<=0:
        raise ValueError('Invalid support guard configuration')
    if s['bound_ratio']!=.5 or s['cap_quantile']!=.95 or not math.isfinite(s['cap']) or s['cap']<=0 or type(s['steps']) is not int or s['steps']<0 or s['ramp_epochs']!=8:
        raise ValueError('Invalid source fallback bound')
    validate_state(s['condition'])
    pr=np.asarray(s['precision']);bounds=np.asarray(s['bounds'])
    if pr.shape!=(6,21,21) or not np.isfinite(pr).all() or not np.allclose(pr,pr.transpose(0,2,1)) or np.linalg.eigvalsh(pr).min()<=0:
        raise ValueError('Invalid source support precision')
    if bounds.shape!=(6,) or not np.isfinite(bounds).all() or np.any(bounds<=0):raise ValueError('Invalid source support bounds')
    if np.any(model.params['c_support_scale']<=0):raise ValueError('Invalid support reference scale')
    h=s['hidden']
    return dict(c_support_w1=(24,h),c_support_b1=(h,),c_support_w2=(h,1),c_support_b2=(1,),c_support_mean=(24,),c_support_scale=(24,))


def analyze(model,x):
    s=model.meta['source_support_guard'];c=s['condition']
    z=(x[:,c['setting_indices']]-array(c['setting_mean']))/array(c['setting_scale'])
    labels=distances(z,array(c['centers'])).argmin(1)
    u=(x[:,c['sensor_indices']]-array(c['sensor_mean'])[labels])/array(c['sensor_scale'])[labels]
    precision=array(s['precision']);bounds=array(s['bounds']);distance=np.empty(len(x))
    if len(x)==1:
        distance[:]=np.sum((u@precision[labels[0]])*u,axis=1)
    else:
        for i in np.unique(labels):
            mask=labels==i;q=u[mask];distance[mask]=np.sum((q@precision[i])*q,axis=1)
    return labels,u,distance,distance>bounds[labels]


def outside(model,x,*,pending=False):
    labels,_,distance,result=analyze(model,x)
    if model.meta.get('source_baseline_recovery'):
        from source_baseline_recovery import strong_from_analysis,strength
        if pending or strength(model)>0:result|=strong_from_analysis(model,x,labels,distance)
    return result


def bound_reference(model,value):
    s=model.meta['source_support_guard'];strength=min(1.,s['steps']/s['ramp_epochs'])
    return value+strength*(np.minimum(value,s['cap'])-value)


def reference(model,x,*,bounded=True):
    p=model.params;s=model.meta['source_support_guard']
    normalized=np.clip((x-p['c_support_mean'])/p['c_support_scale'],-10,10)
    h=np.tanh(normalized@p['c_support_w1']+p['c_support_b1'])
    value=np.maximum(0.,(h@p['c_support_w2']+p['c_support_b2'])[:,0]*s['target_scale']+s['target_mean'])
    if not bounded:return value
    if model.meta.get('source_baseline_recovery'):
        return apply_reference(model,prepare_reference(model,x,raw=value))
    return bound_reference(model,value)


def prepare_reference(model,x,*,raw=None):
    if raw is None:raw=reference(model,x,bounded=False)
    if model.meta.get('source_baseline_recovery'):
        from source_baseline_recovery import fixed_target
        target,strong=fixed_target(model,x,raw)
        if model.meta.get('source_robust_native'):
            from source_robust_native import forecast
            # Strong anomalies always use the recovery target. The native
            # branch is masked in both prediction and its training gradient.
            fixed=np.zeros_like(raw)
            keep=~strong
            if len(x)>=256:
                # Match the same numeric subsets used by predict(), allowing
                # the fixed training-head cache to reuse migration checks.
                support=outside(model,x,pending=True)
                groups=(keep&support,keep&~support)
            else:groups=(keep,)
            for group in groups:
                if np.any(group):fixed[group]=forecast(model,x[group],raw[group])
            return raw,target,strong,fixed
        return raw,target,strong
    return raw


def apply_reference(model,prepared):
    if not isinstance(prepared,tuple):return bound_reference(model,prepared)
    raw,target,strong=prepared[:3];value=bound_reference(model,raw)
    from source_baseline_recovery import strength
    amount=strength(model)
    protected=value if amount==0 else target if amount==1 else value+amount*(target-value)
    if len(prepared)==4:
        from source_robust_native import mixture
        value=mixture(model,value,prepared[3])
    return np.where(strong,protected,value)


def predict(model,x,native):
    x=np.asarray(x)
    if x.ndim!=2 or x.shape[1]!=24 or not np.isfinite(x).all():raise ValueError('Invalid C support query')
    use=outside(model,x)
    if not np.any(use):return native(x)
    result=np.empty(len(x),dtype=float);result[use]=reference(model,x[use])
    if np.any(~use):result[~use]=native(x[~use])
    return result
