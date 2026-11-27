"""Bounded C correction with two source-fitted, portable histogram heads."""
import hashlib
import json
from collections import OrderedDict
import math
import numpy as np
import source_quantile_trees as trees
NAMES=('comp_ref_w1','comp_ref_b1','comp_ref_w2','comp_ref_b2','comp_residual_values','comp_direct_values')


def validate(model):
    state=model.meta['source_compensation'];required={'version','steps','ramp_epochs','maximum','strength','cap','fit_rows','fit_seed','heads'}
    if not isinstance(state,dict) or set(state)!=required or state['version']!=1 or set(state['heads'])!={'residual','direct'}:raise ValueError('Invalid compensation schema')
    for key in ('steps','ramp_epochs','fit_rows','fit_seed'):
        if type(state[key]) is not int or state[key]<0:raise ValueError('Invalid compensation age')
    if not 1<=state['ramp_epochs']<=64 or state['fit_rows']==0:raise ValueError('Invalid compensation age')
    for key in ('maximum','strength','cap'):
        if type(state[key]) not in (int,float) or not math.isfinite(state[key]):raise ValueError('Invalid compensation numeric state')
    if not 0<state['cap']<=60 or not 0<state['maximum']<=.25 or not math.isclose(state['strength'],state['maximum']*min(1.,state['steps']/state['ramp_epochs']),abs_tol=1e-12):raise ValueError('Invalid compensation strength')
    if model.meta['task']!='regression' or len(model.meta.get('raw_paths',[]))!=24:raise ValueError('Compensation requires C raw inputs')
    shapes={f'comp_ref_{k}':model.params[k].shape for k in ('w1','b1','w2','b2')}
    for head,size in [('residual',25),('direct',len(model.mean))]:
        name=f'comp_{head}_values';n=trees.validate(state['heads'][head],size,model.params[name],max_nodes=50000);shapes[name]=(n,)
    return shapes


def reference(model,z):
    p=model.params;hidden=np.tanh(z@p['comp_ref_w1']+p['comp_ref_b1'])
    return np.maximum(0.,(hidden@p['comp_ref_w2']+p['comp_ref_b2'])[:,0]*model.meta['target_scale']+model.meta['target_mean'])


def outputs(model,x,normalized=None):
    state=model.meta['source_compensation'];z=model.normalized(x) if normalized is None else normalized
    ref=reference(model,z)
    residual=trees.predict_values(np.c_[x,ref],state['heads']['residual'],model.params['comp_residual_values'])
    direct=trees.predict_values(z,state['heads']['direct'],model.params['comp_direct_values'])
    return residual,direct


def training_outputs(model,x,normalized=None):
    # Only batch feature transforms are memoized; single-row serving stays live.
    # Full content keys detect in-place changes to inputs, trees or reference
    # weights. Backbone updates and ramp strength intentionally do not matter.
    if len(x)<256:return outputs(model,x,normalized)
    digest=hashlib.sha256(x.tobytes())
    for value in (model.mean,model.scale,*(model.params[n] for n in NAMES)):
        digest.update(value.tobytes())
    geometry=json.dumps(model.meta['source_compensation']['heads'],sort_keys=True,separators=(',',':'),allow_nan=False)
    if getattr(model,'_compensation_geometry',None)!=geometry:
        from numeric_runtime import clear
        clear();model._compensation_geometry=geometry
    digest.update(geometry.encode())
    digest.update(json.dumps(dict(
        target_mean=model.meta['target_mean'],target_scale=model.meta['target_scale'],
        condition=model.meta.get('condition_state'),feature=model.meta.get('feature_transform')),
        sort_keys=True,separators=(',',':'),allow_nan=False).encode())
    key=(x.shape,x.dtype.str,digest.digest())
    cache=getattr(model,'_compensation_batches',None)
    if cache is None:cache=model._compensation_batches=OrderedDict()
    if key in cache:
        cache.move_to_end(key);return cache[key]
    value=outputs(model,x,normalized)
    if sum(v.nbytes for v in value)<=4*1024*1024:
        while cache and (len(cache)>=2 or sum(a.nbytes for pair in cache.values() for a in pair)+sum(a.nbytes for a in value)>8*1024*1024):
            cache.popitem(last=False)
        for v in value:v.flags.writeable=False
        cache[key]=value
    return value


def mixture(base,residual,direct,strength,cap):
    positive=np.maximum(base,0.);u=np.tanh((direct-positive)/cap)
    value=positive+strength*cap*(np.tanh(residual/cap)+u)
    derivative=(1-strength*(1-u*u))*(base>0)*(value>0)
    return np.maximum(0.,value),derivative


def combine(model,x,base,normalized=None):
    state=model.meta['source_compensation']
    if not state['strength']:return base
    return mixture(base,*training_outputs(model,x,normalized),state['strength'],state['cap'])[0]


def advance(model):
    s=model.meta['source_compensation'];s['steps']+=1;s['strength']=s['maximum']*min(1.,s['steps']/s['ramp_epochs'])


def initialize(model,x,y,spec):
    if model.meta.get('source_compensation') or model.meta.get('residual_state'):raise ValueError('Compensation initialization requires a plain C backbone')
    from sklearn.ensemble import HistGradientBoostingRegressor
    z=model.normalized(x)
    # Residual input must match the stored backbone reference. The support
    # guard is applied after this branch and may replace a different subset.
    base=model._predict_unguarded(x) if model.meta.get('source_support_guard') else model.predict(x)
    seed=spec.get('seed',42);leaves=spec.get('leaves',63)
    common=dict(max_iter=350,learning_rate=.04,min_samples_leaf=40,early_stopping=False,random_state=seed)
    fitted={
        'residual':HistGradientBoostingRegressor(loss='squared_error',max_leaf_nodes=leaves,l2_regularization=10.,**common).fit(np.c_[x,base],y-base),
        'direct':HistGradientBoostingRegressor(loss='quantile',quantile=.4,max_leaf_nodes=15,l2_regularization=20.,**common).fit(z,y)}
    state=dict(version=1,steps=0,ramp_epochs=8,maximum=spec.get('strength',.1),strength=0.,cap=spec.get('cap',10.),fit_rows=len(y),fit_seed=seed,heads={})
    for key in ('w1','b1','w2','b2'):model.params[f'comp_ref_{key}']=model.params[key].copy()
    for head,est in fitted.items():
        cfg,values=trees.export(est);cfg.update(version=1,steps=0,ramp_epochs=8,maximum=.25,strength=0.,quantile=.4,fit_rows=len(y),fit_seed=seed,optimizer='source_histogram_quantile_v1')
        state['heads'][head]=cfg;model.params[f'comp_{head}_values']=values
    for name in NAMES:model.first[name]=np.zeros_like(model.params[name]);model.second[name]=np.zeros_like(model.params[name])
    model.meta['source_compensation']=state;model.meta['parameter_count']=sum(v.size for v in model.params.values());model.validate()
    actual=outputs(model,x)
    for got,expected in zip(actual,[fitted['residual'].predict(np.c_[x,base]),fitted['direct'].predict(z)]):
        if not np.allclose(got,expected,rtol=1e-10,atol=1e-8):raise ValueError('Portable compensation mismatch')
