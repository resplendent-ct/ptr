"""Training-only feature fitting; inference uses numeric inputs only."""
import json
import numpy as np


def distances(x,centers):
    return np.maximum(0,(x*x).sum(1)[:,None]+(centers*centers).sum(1)[None,:]-2*x@centers.T)


def fit_conditions(x,paths):
    names=[json.loads(p)[0][1] for p in paths]
    si=[i for i,n in enumerate(names) if n=='settings'];vi=[i for i,n in enumerate(names) if n=='sensors']
    if len(si)!=3 or len(vi)!=21:raise ValueError('C numeric schema differs')
    mean=x[:,si].mean(0);scale=x[:,si].std(0);scale[scale<1e-12]=1
    z=(x[:,si]-mean)/scale;chosen=[0]
    while len(chosen)<6:chosen.append(int(distances(z,z[chosen]).min(1).argmax()))
    centers=z[chosen].copy()
    for _ in range(25):
        labels=distances(z,centers).argmin(1)
        updated=np.asarray([z[labels==k].mean(0) if np.any(labels==k) else centers[k] for k in range(6)])
        if np.allclose(centers,updated,rtol=0,atol=1e-10):break
        centers=updated
    labels=distances(z,centers).argmin(1);means=[];scales=[]
    for k in range(6):
        local=x[labels==k][:,vi] if np.any(labels==k) else x[:,vi]
        means.append(local.mean(0));s=local.std(0);s[s<1e-12]=1;scales.append(s)
    return {'setting_indices':si,'sensor_indices':vi,'setting_mean':mean.tolist(),'setting_scale':scale.tolist(),
            'centers':centers.tolist(),'sensor_mean':np.asarray(means).tolist(),'sensor_scale':np.asarray(scales).tolist()}


def extra_features(x,kind,state=None):
    if kind=='raw_plus_signed_log':return np.sign(x)*np.log1p(np.abs(x))
    if kind=='raw_log_physics':
        h=x[:,state['horizontal']];v=x[:,state['vertical']]
        bh=np.abs(x[:,state['bands_h']]);bv=np.abs(x[:,state['bands_v']])
        th=bh.sum(1,keepdims=True);tv=bv.sum(1,keepdims=True)
        physics=np.concatenate([bh/(th+1e-12),bv/(tv+1e-12),
                                np.clip(np.log(np.abs(h)+1e-12)-np.log(np.abs(v)+1e-12),-20,20),
                                np.clip(np.log(th+1e-12)-np.log(tv+1e-12),-20,20)],axis=1)
        return np.concatenate([np.sign(x)*np.log1p(np.abs(x)),physics],axis=1)
    if kind!='condition_sensors':raise ValueError('unknown feature transformation')
    z=(x[:,state['setting_indices']]-np.asarray(state['setting_mean']))/np.asarray(state['setting_scale'])
    label=distances(z,np.asarray(state['centers'])).argmin(1)
    sensors=(x[:,state['sensor_indices']]-np.asarray(state['sensor_mean'])[label])/np.asarray(state['sensor_scale'])[label]
    return np.concatenate([np.clip(sensors,-10,10),np.eye(6)[label]],axis=1)


def physics_schema(paths):
    lookup={(json.loads(p)[1][1],json.loads(p)[2][1]):i for i,p in enumerate(paths)}
    names=sorted(k[1] for k in lookup if k[0]=='horizontal')
    if len(names)!=17:raise ValueError('expected 17 paired vibration features')
    bands=[n for n in names if n.startswith('band')]
    return {'horizontal':[lookup['horizontal',n] for n in names],'vertical':[lookup['vertical',n] for n in names],
            'bands_h':[lookup['horizontal',n] for n in bands],'bands_v':[lookup['vertical',n] for n in bands]}


def validate_state(s):
    if sorted(s['setting_indices']+s['sensor_indices'])!=list(range(24)):raise ValueError('invalid condition schema')
    for k,shape in [('setting_mean',(3,)),('setting_scale',(3,)),('centers',(6,3)),('sensor_mean',(6,21)),('sensor_scale',(6,21))]:
        a=np.asarray(s[k])
        if a.shape!=shape or not np.isfinite(a).all() or ('scale' in k and np.any(a<=0)):raise ValueError('invalid condition statistics')
