"""Small source-fitted energy polynomial; zero-effect migration and damped updates."""
import hashlib
import math
import numpy as np
from numeric_runtime import array, triangle_indices

NAME='energy_poly_coef'
INDICES=[0,1,2,17,18,19]


def standard(x):
    mean=x.mean(0);scale=x.std(0);scale[scale<1e-12]=1.
    return mean,scale


def polynomial(x):
    i,j=triangle_indices(x.shape[1]);return np.c_[x,x[:,i]*x[:,j]]


def features(model,x):
    s=model.meta['source_energy_correction']
    z=(np.log(np.maximum(abs(x[:,s['indices']]),1e-12))-array(s['mean']))/array(s['scale'])
    phi=(polynomial(z)-array(s['poly_mean']))/array(s['poly_scale'])
    return np.c_[phi,np.ones(len(x))]


def initialize(model,x,y,spec):
    if model.meta.get('source_energy_correction'):return
    if model.meta['task']!='regression' or x.shape[1]!=34:raise ValueError('Energy correction requires B features')
    cutoff=float(spec.get('cutoff',500.));mask=y>=cutoff
    if mask.sum()<64:raise ValueError('Insufficient source long-life examples')
    z=np.log(np.maximum(abs(x[mask][:,INDICES]),1e-12));mean,scale=standard(z);phi=polynomial((z-mean)/scale);pm,ps=standard(phi)
    state=dict(version=1,indices=INDICES.copy(),mean=mean.tolist(),scale=scale.tolist(),poly_mean=pm.tolist(),poly_scale=ps.tolist(),
               target_mean=float(y[mask].mean()),target_scale=max(float(y[mask].std()),1.),cutoff=cutoff,alpha=float(spec.get('alpha',10.)),
               steps=0,ramp_epochs=8,maximum=.25,damping=.5,positive_floor=750.,negative_floor=0.,gate_width=240.,fit_rows=int(mask.sum()))
    model.meta['source_energy_correction']=state
    for group in (model.params,model.first,model.second):group[NAME]=np.zeros(28,dtype=np.float64)
    model.meta['parameter_count']=sum(v.size for v in model.params.values());model.validate()


def validate(model):
    s=model.meta['source_energy_correction']
    fields={'version','indices','mean','scale','poly_mean','poly_scale','target_mean','target_scale','cutoff','alpha','steps','ramp_epochs','maximum','damping','positive_floor','negative_floor','gate_width','fit_rows'}
    if not isinstance(s,dict) or set(s)!=fields or s['version']!=1 or s['indices']!=INDICES:raise ValueError('Invalid energy schema')
    if model.meta['task']!='regression' or len(model.meta.get('raw_paths',model.meta['paths']))!=34:raise ValueError('Energy task mismatch')
    for k,n in [('mean',6),('scale',6),('poly_mean',27),('poly_scale',27)]:
        a=np.asarray(s[k],dtype=float)
        if a.shape!=(n,) or not np.isfinite(a).all() or ('scale' in k and np.any(a<=0)):raise ValueError('Invalid energy scaling')
    for k in ('steps','ramp_epochs','fit_rows'):
        if type(s[k]) is not int or s[k]<0:raise ValueError('Invalid energy age')
    if not 1<=s['ramp_epochs']<=64 or s['fit_rows']<64:raise ValueError('Invalid energy source size')
    for k in ('target_mean','target_scale','cutoff','alpha','maximum','damping','positive_floor','negative_floor','gate_width'):
        if type(s[k]) not in (int,float) or not math.isfinite(s[k]):raise ValueError('Invalid energy numeric value')
    if not (s['target_scale']>0 and s['alpha']>0 and 0<s['maximum']<=.25 and 0<s['damping']<=1 and 0<=s['cutoff']<=1000 and 0<=s['negative_floor']<=s['positive_floor']<=2000 and s['gate_width']>0):raise ValueError('Invalid energy bounds')
    return {NAME:(28,)}


def direct(model,x):
    s=model.meta['source_energy_correction'];return (features(model,x)@model.params[NAME])*s['target_scale']+s['target_mean']


def mixture(base,head,state):
    strength=state['maximum']*min(1.,state['steps']/state['ramp_epochs'])
    delta=head-base;floor=np.where(delta<0,state['negative_floor'],state['positive_floor']);coordinate=(base-floor)/state['gate_width'];gate=np.clip(coordinate,0,1)
    dg=((coordinate>0)&(coordinate<1))/state['gate_width']
    value=base+strength*gate*delta
    derivative=1+strength*(dg*delta-gate)
    return np.maximum(0.,value),derivative*(value>0)


def combine(model,x,base):
    state=model.meta['source_energy_correction']
    if not state['steps']:return base
    return mixture(base,direct(model,x),state)[0]


def fit_epoch(model,x,y):
    s=model.meta['source_energy_correction'];mask=y>=s['cutoff']
    if mask.sum()<64:return False  # Keep inherited head; backbone still trains.
    # A content key detects mutable training arrays; no validation rows enter.
    key=hashlib.sha256(x.tobytes()+y.tobytes()).digest();cached=getattr(model,'_energy_fit',None)
    if cached is None or cached[0]!=key:
        phi=features(model,x[mask]);target=(y[mask]-s['target_mean'])/s['target_scale'];reg=np.eye(28)*s['alpha'];reg[-1,-1]=0.
        optimum=np.linalg.solve(phi.T@phi+reg,phi.T@target);model._energy_fit=(key,optimum)
    else:optimum=cached[1]
    model.params[NAME]+=s['damping']*(optimum-model.params[NAME]);s['steps']+=1
