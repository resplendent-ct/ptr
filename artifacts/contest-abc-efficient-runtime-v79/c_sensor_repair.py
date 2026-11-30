"""Source-only nonlinear conditional repair of one inconsistent C sensor.

Each channel is predicted from the other channels and their squared values.
The source fit is frozen; current numeric queries alone select a correction.
"""
import hashlib
import numpy as np
from numeric_runtime import array
NAMES=('c_sensor_repair_coefficients','c_sensor_repair_thresholds')


def features(z):
    z=np.clip(z,-8.,8.)
    return np.c_[z,z*z,np.ones(len(z))]


def initialize(model,x):
    if model.meta.get('c_sensor_repair'):return
    from source_baseline_recovery import analyze
    labels,z,*_=analyze(model,x);constant=np.asarray(model.meta['source_baseline_recovery']['constant_mask'],bool)
    weights=np.zeros((6,43,21));threshold=np.zeros((6,21))
    for k in range(6):
        a=features(z[labels==k]);target=z[labels==k]
        gram=a.T@a;cross=a.T@target
        for j in np.flatnonzero(~constant[k]):
            keep=np.ones(43,bool);keep[[j,21+j]]=False
            weights[k,keep,j]=np.linalg.solve(gram[np.ix_(keep,keep)]+100.*np.eye(41),cross[keep,j])
        threshold[k]=np.maximum(np.quantile(abs(target-a@weights[k]),.995,axis=0),.01)
    model.meta['c_sensor_repair']=dict(version=2,quantile=.995,amount=.5,ridge=100.,input_clip=8.,fit_rows=len(x),source_sha256=hashlib.sha256(np.asarray(x,dtype='<f8').tobytes()).hexdigest())
    for name,value in zip(NAMES,(weights.reshape(258,21),threshold)):
        model.params[name]=value;model.first[name]=np.zeros_like(value);model.second[name]=np.zeros_like(value)
    model.meta['parameter_count']=sum(v.size for v in model.params.values());model.validate()


def validate(model):
    s=model.meta['c_sensor_repair']
    if not isinstance(s,dict) or set(s)!={'version','quantile','amount','ridge','input_clip','fit_rows','source_sha256'} or s['version']!=2 or s['quantile']!=.995 or s['amount']!=.5 or s['ridge']!=100. or s['input_clip']!=8. or not model.meta.get('source_baseline_recovery'):
        raise ValueError('Invalid sensor repair schema')
    weights=model.params.get(NAMES[0]);threshold=model.params.get(NAMES[1])
    if weights is None or weights.shape!=(258,21) or not np.isfinite(weights).all():raise ValueError('Invalid repair coefficients')
    if threshold is None or threshold.shape!=(6,21) or not np.isfinite(threshold).all() or np.any(threshold<.01):raise ValueError('Invalid conditional thresholds')
    weights=weights.reshape(6,43,21)
    j=np.arange(21)
    if np.any(weights[:,j,j]!=0) or np.any(weights[:,21+j,j]!=0):raise ValueError('A conditional sensor must exclude its own value')
    if type(s['fit_rows']) is not int or s['fit_rows']<192 or not isinstance(s['source_sha256'],str) or len(s['source_sha256'])!=64 or any(c not in '0123456789abcdef' for c in s['source_sha256']):raise ValueError('Invalid sensor repair provenance')
    return dict(zip(NAMES,((258,21),(6,21))))


def corrected(model,x,analysis=None):
    from source_baseline_recovery import analyze
    labels,z,_,_,strong=analyze(model,x) if analysis is None else analysis
    if np.all(strong):return np.empty(0,dtype=np.intp),np.empty((0,np.asarray(x).shape[1]))
    g=model.meta['source_support_guard'];constant=array(model.meta['source_baseline_recovery']['constant_mask'],dtype=bool)
    estimate=np.einsum('ni,nij->nj',features(z),model.params[NAMES[0]].reshape(6,43,21)[labels]);normal=np.where(constant[labels],0.,abs(z-estimate)/model.params[NAMES[1]][labels]);col=normal.argmax(1)
    use=(~strong)&(normal[np.arange(len(x)),col]>1.);ix=np.flatnonzero(use);fixed=np.asarray(x)[ix].copy()
    if len(ix):
        u=z[ix].copy();u[np.arange(len(ix)),col[ix]]=estimate[ix,col[ix]];c=g['condition'];fixed[:,c['sensor_indices']]=u*array(c['sensor_scale'])[labels[ix]]+array(c['sensor_mean'])[labels[ix]]
    return ix,fixed


def combine(model,x,p,analysis=None):
    ix,fixed=corrected(model,x,analysis=analysis)
    if not len(ix):return p
    result=p.copy();result[ix]+=.5*(model._predict_without_sensor_repair(fixed)-p[ix]);return result
