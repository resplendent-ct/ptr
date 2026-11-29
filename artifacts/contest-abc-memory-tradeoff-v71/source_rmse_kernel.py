"""Compact local source-residual learning for B.

Geometry is fitted only from current numeric training inputs. New coefficients
start at zero, inherited tensors and moments survive, and every coefficient
update uses current training targets. Query order and identities are irrelevant.
"""
import copy
import math
import numpy as np
from numeric_runtime import array
from source_life_risk import INDICES

NAMES=('rmse_centers','rmse_coef')
COUNT=256

def distance(a,b):
    return np.maximum(0.,(a*a).sum(1)[:,None]+(b*b).sum(1)[None,:]-2*a@b.T)

def basis(model,x):
    s=model.meta['source_rmse_kernel']
    z=np.clip((np.log(np.maximum(abs(x[:,INDICES]),1e-10))-array(s['mean']))/array(s['scale']),-8,8)
    return np.exp(-distance(z,model.params['rmse_centers'])/s['bandwidth'])

def residual(model,x):
    return basis(model,x)@model.params['rmse_coef']

def combine(model,x,base):
    return np.maximum(0.,base+residual(model,x))

def initialize(model,x):
    if model.meta.get('source_rmse_kernel'):return
    if len(x)<512 or x.shape[1]!=34 or model.meta.get('input_alignment'):
        raise ValueError('RMSE kernel requires sufficient unaligned B source rows')
    from sklearn.preprocessing import StandardScaler
    from sklearn.cluster import MiniBatchKMeans
    from threadpoolctl import threadpool_limits
    sc=StandardScaler().fit(np.log(np.maximum(abs(x[:,INDICES]),1e-10)))
    z=np.clip(sc.transform(np.log(np.maximum(abs(x[:,INDICES]),1e-10))),-8,8)
    with threadpool_limits(limits=1):
        centers=MiniBatchKMeans(n_clusters=COUNT,n_init=3,random_state=580103,max_iter=100,batch_size=2048).fit(z).cluster_centers_
    cd=distance(centers,centers);width=.1*float(np.median(cd[cd>0]))
    model.meta['source_rmse_kernel']=dict(version=1,steps=0,fit_rows=len(x),seed=580103,
        mean=sc.mean_.tolist(),scale=sc.scale_.tolist(),bandwidth=width,ridge=1000.,damping=.25)
    for name,v in zip(NAMES,(centers,np.zeros(COUNT))):
        model.params[name]=v;model.first[name]=np.zeros_like(v);model.second[name]=np.zeros_like(v)
    model.meta['parameter_count']=sum(v.size for v in model.params.values());model.validate()

def validate(model):
    s=model.meta['source_rmse_kernel']
    required={'version','steps','fit_rows','seed','mean','scale','bandwidth','ridge','damping'}
    if not isinstance(s,dict) or set(s)!=required or s['version']!=1:raise ValueError('Invalid RMSE kernel schema')
    if len(model.meta.get('raw_paths',model.meta['paths']))!=34 or model.meta['task']!='regression':raise ValueError('RMSE kernel task mismatch')
    if type(s['steps']) is not int or s['steps']<0 or type(s['fit_rows']) is not int or s['fit_rows']<512 or s['seed']!=580103:raise ValueError('Invalid RMSE kernel fit record')
    for name in ('mean','scale'):
        a=np.asarray(s[name]);
        if a.shape!=(14,) or not np.isfinite(a).all() or (name=='scale' and np.any(a<=0)):raise ValueError('Invalid RMSE kernel normalization')
    if not math.isfinite(s['bandwidth']) or s['bandwidth']<=0 or s['ridge']!=1000. or s['damping']!=.25:raise ValueError('Invalid RMSE kernel regularization')
    return {'rmse_centers':(COUNT,14),'rmse_coef':(COUNT,)}

def prepare(model,x):
    from scipy.linalg import cho_factor
    s=model.meta['source_rmse_kernel'];phi=basis(model,x)
    kernel=np.exp(-distance(model.params['rmse_centers'],model.params['rmse_centers'])/s['bandwidth'])
    factor=cho_factor(phi.T@phi+s['ridge']*kernel+np.eye(COUNT)*1e-5)
    return dict(phi=phi,factor=factor)

def fit_epoch(model,x,y,prepared):
    from scipy.linalg import cho_solve
    reference=copy.copy(model);reference.meta=dict(model.meta);reference.meta.pop('source_rmse_kernel')
    target=y-reference.predict(x)
    optimum=cho_solve(prepared['factor'],prepared['phi'].T@target)
    if not np.isfinite(optimum).all():raise ValueError('Nonfinite RMSE kernel update')
    s=model.meta['source_rmse_kernel'];model.params['rmse_coef']+=s['damping']*(optimum-model.params['rmse_coef']);s['steps']+=1
