"""Source-fitted confidence gate, introduced at zero effect on the parent.

The tree predicts P(RUL < 1500) from spectral inputs. Its source conditional
lower quartile bounds only confident overpredictions. No validation rows,
identities, or inference batch statistics enter fitting or prediction.
"""
import math
import numpy as np
from numeric_runtime import array, triangle_indices
import source_quantile_trees as trees
from source_life_risk import INDICES

NAME='envelope_values'


def initialize(model,x,y,spec):
    if model.meta.get('source_risk_envelope'):return
    if model.meta.get('input_alignment') or not model.meta.get('source_life_risk') or x.shape[1]!=34 or len(y)<512:
        raise ValueError('Envelope requires an unaligned inherited B risk model')
    labels=y<1500.
    if min(np.count_nonzero(labels),np.count_nonzero(~labels))<40:raise ValueError('Insufficient source envelope classes')
    from sklearn.preprocessing import StandardScaler
    from sklearn.ensemble import HistGradientBoostingClassifier
    raw=np.log(np.maximum(abs(x[:,INDICES]),1e-10));sc=StandardScaler().fit(raw);z=sc.transform(raw)
    seed=int(spec.get('seed',42))
    est=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=7,l2_regularization=10.,
        random_state=seed,early_stopping=False).fit(z,labels)
    geometry,values=trees.export(est)
    state=dict(version=1,steps=0,ramp_epochs=8,maximum=.75,confidence=.95,cutoff=1500.,quantile=.25,
        target=float(np.quantile(y[labels],.25)),mean=sc.mean_.tolist(),scale=sc.scale_.tolist(),
        fit_rows=len(y),fit_seed=seed,geometry=geometry)
    model.meta['source_risk_envelope']=state;model.params[NAME]=values
    model.first[NAME]=np.zeros_like(values);model.second[NAME]=np.zeros_like(values)
    model.meta['parameter_count']=sum(v.size for v in model.params.values());model.validate()
    np.testing.assert_allclose(probabilities(model,x),est.predict_proba(z)[:,1],rtol=1e-10,atol=1e-12)


def validate(model):
    s=model.meta['source_risk_envelope']
    required={'version','steps','ramp_epochs','maximum','confidence','cutoff','quantile','target','mean','scale','fit_rows','fit_seed','geometry'}
    if not isinstance(s,dict) or set(s)!=required or s['version']!=1:raise ValueError('Invalid source envelope schema')
    if model.meta['task']!='regression' or len(model.meta.get('raw_paths',model.meta['paths']))!=34:raise ValueError('Envelope task mismatch')
    for k in ('steps','ramp_epochs','fit_rows','fit_seed'):
        if type(s[k]) is not int or s[k]<0:raise ValueError('Invalid envelope age')
    if s['ramp_epochs']!=8 or s['fit_rows']<512 or s['fit_seed']>=2**32:raise ValueError('Invalid envelope source state')
    for k in ('maximum','confidence','cutoff','quantile','target'):
        if type(s[k]) not in (int,float) or not math.isfinite(s[k]):raise ValueError('Invalid envelope scalar')
    if s['maximum']!=.75 or s['confidence']!=.95 or s['cutoff']!=1500. or s['quantile']!=.25 or not 0<=s['target']<s['cutoff']:
        raise ValueError('Invalid envelope bounds')
    for k in ('mean','scale'):
        v=np.asarray(s[k],dtype=float)
        if v.shape!=(14,) or not np.isfinite(v).all() or (k=='scale' and np.any(v<=0)):raise ValueError('Invalid envelope scaler')
    g=s['geometry']
    if not isinstance(g,dict) or set(g)!={'roots','nodes','intercept'} or len(g['roots'])!=100:raise ValueError('Invalid envelope forest')
    # Reuse the checked scalar forest geometry; its output is a logit here.
    checked=dict(g,version=1,steps=0,ramp_epochs=8,maximum=.5,strength=0.,quantile=.25,
        fit_rows=s['fit_rows'],fit_seed=s['fit_seed'],optimizer='source_histogram_quantile_v1')
    size=trees.validate(checked,14,model.params[NAME],max_nodes=1300)
    return {NAME:(size,)}


def probabilities(model,x):
    s=model.meta['source_risk_envelope']
    z=(np.log(np.maximum(abs(x[:,INDICES]),1e-10))-array(s['mean']))/array(s['scale'])
    logit=trees.predict_values(z,s['geometry'],model.params[NAME])
    return 1/(1+np.exp(-np.clip(logit,-700,700)))


def mixture(base,prob,state):
    strength=state['maximum']*min(1.,state['steps']/state['ramp_epochs'])
    gate=strength*np.clip((prob-state['confidence'])/(1-state['confidence']),0,1)
    value=base-gate*np.maximum(base-state['target'],0)
    return np.maximum(0.,value),(1-gate*(base>state['target']))*(value>0)


def combine(model,x,base):
    state=model.meta['source_risk_envelope']
    return mixture(base,probabilities(model,x),state)[0] if state['steps'] else base


def advance(model):model.meta['source_risk_envelope']['steps']+=1
