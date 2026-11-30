"""Compact source kernel and spectral-life experts with inherited updates."""
import math
import numpy as np
from numeric_runtime import array, triangle_indices
NAMES=('spectral_centers','spectral_kernel_coef','spectral_energy_coef')


def validate(model):
    s=model.meta['source_spectral_mix'];fields={'version','steps','ramp_epochs','fit_rows','fit_seed','kernel_mean','kernel_scale','bandwidth','target_mean','target_scale','energy_mean','energy_scale','energy_indices','energy_strength','kernel_strength','positive_floor','negative_floor','gate_width'}
    if 'kernel_cap' in s:
        fields.add('kernel_cap')
        if type(s['kernel_cap']) not in (int,float) or not math.isfinite(s['kernel_cap']) or not 60.<=s['kernel_cap']<=120.:raise ValueError('Invalid legacy spectral cap')
    if not isinstance(s,dict) or set(s)!=fields or s['version']!=1:raise ValueError('Invalid spectral mixture schema')
    for key in ('steps','ramp_epochs','fit_rows','fit_seed'):
        if type(s[key]) is not int or s[key]<0:raise ValueError('Invalid spectral mixture integer')
    if not 1<=s['ramp_epochs']<=64 or s['fit_rows']<512 or not 0<=s['fit_seed']<2**32 or s['energy_indices']!=[2,19]:raise ValueError('Invalid spectral mixture architecture')
    for key,size in [('kernel_mean',len(model.mean)),('kernel_scale',len(model.mean)),('energy_mean',2),('energy_scale',2)]:
        a=np.asarray(s[key],dtype=float)
        if a.shape!=(size,) or not np.isfinite(a).all() or (key.endswith('scale') and np.any(a<=0)):raise ValueError('Invalid spectral scaler')
    for key in ('bandwidth','target_mean','target_scale','energy_strength','kernel_strength','positive_floor','negative_floor','gate_width'):
        if type(s[key]) not in (int,float) or not math.isfinite(s[key]):raise ValueError('Invalid spectral configuration')
    if min(s['bandwidth'],s['target_scale'],s['gate_width'])<=0 or not 0<=s['kernel_strength']<=1 or not 0<s['energy_strength']<=1 or not 0<=s['negative_floor']<=s['positive_floor']<=2000:raise ValueError('Invalid spectral strengths')
    return dict(spectral_centers=(512,len(model.mean)),spectral_kernel_coef=(512,),spectral_energy_coef=(3,))


def initialize(model,x,y,spec):
    if model.meta.get('source_spectral_mix'):raise ValueError('Spectral mixture already initialized')
    if model.meta['task']!='regression' or x.shape[1]!=34:raise ValueError('Spectral mixture schema differs')
    from sklearn.preprocessing import StandardScaler
    from sklearn.cluster import MiniBatchKMeans
    from sklearn.metrics.pairwise import euclidean_distances
    from sklearn.linear_model import Ridge
    from scipy.linalg import cho_factor,cho_solve
    seed=spec.get('seed',42);sc=StandardScaler().fit(model.normalized(x));z=np.clip(sc.transform(model.normalized(x)),-10,10);km=MiniBatchKMeans(n_clusters=512,random_state=seed,n_init=3,batch_size=2048,max_iter=100).fit(z);centers=km.cluster_centers_;distance=euclidean_distances(z,centers,squared=True);center_distance=euclidean_distances(centers,centers,squared=True);bandwidth=float(np.median(center_distance[center_distance>0])*10.);phi=np.exp(-distance/bandwidth);kernel=np.exp(-center_distance/bandwidth);ym=float(y.mean());ys=float(y.std());coef=cho_solve(cho_factor(phi.T@phi+kernel+np.eye(512)*1e-7),phi.T@((y-ym)/ys))
    use=y>=240.;energy=np.log1p(abs(x[:,[2,19]]));es=StandardScaler().fit(energy[use]);est=Ridge(alpha=100.).fit(es.transform(energy[use]),y[use]);linear=np.r_[est.coef_,est.intercept_]
    s=dict(version=1,steps=0,ramp_epochs=8,fit_rows=len(y),fit_seed=seed,kernel_mean=sc.mean_.tolist(),kernel_scale=sc.scale_.tolist(),bandwidth=bandwidth,target_mean=ym,target_scale=ys,energy_mean=es.mean_.tolist(),energy_scale=es.scale_.tolist(),energy_indices=[2,19],energy_strength=spec.get('energy_strength',.5),kernel_strength=spec.get('kernel_strength',.5),positive_floor=spec.get('positive_floor',750.),negative_floor=spec.get('negative_floor',0.),gate_width=240.)
    model.meta['source_spectral_mix']=s
    for key,value in zip(NAMES,[centers,coef,linear]):model.params[key]=np.asarray(value,dtype=np.float64);model.first[key]=np.zeros_like(value);model.second[key]=np.zeros_like(value)
    model.meta['parameter_count']=sum(v.size for v in model.params.values());model.validate()


def heads(model,x,normalized=None):
    normalized=model.normalized(x) if normalized is None else normalized
    s=model.meta['source_spectral_mix'];z=np.clip((normalized-array(s['kernel_mean']))/array(s['kernel_scale']),-10,10);centers=model.params['spectral_centers'];result=np.empty(len(x))
    for start in range(0,len(x),1024):
        q=z[start:start+1024];distance=np.maximum(0,(q*q).sum(1)[:,None]+(centers*centers).sum(1)[None,:]-2*q@centers.T);result[start:start+1024]=np.exp(-distance/s['bandwidth'])@model.params['spectral_kernel_coef']*s['target_scale']+s['target_mean']
    energy=(np.log1p(abs(x[:,s['energy_indices']]))-array(s['energy_mean']))/array(s['energy_scale']);coef=model.params['spectral_energy_coef'];return result,energy@coef[:2]+coef[2]


def mixture(base,kernel,energy,state):
    cap=state.get('kernel_cap',60.)
    fraction=min(1.,state['steps']/state['ramp_epochs']);delta=energy-base;floor=np.where(delta<0,state['negative_floor'],state['positive_floor']);coordinate=(base-floor)/state['gate_width'];gate=np.clip(coordinate,0,1);dg=((coordinate>0)&(coordinate<1))/state['gate_width'];bounded=np.tanh((kernel-base)/cap)
    value=base+fraction*(state['energy_strength']*gate*delta+state['kernel_strength']*cap*bounded)
    derivative=1+fraction*(state['energy_strength']*(dg*delta-gate)-state['kernel_strength']*(1-bounded*bounded))
    return np.maximum(value,0),derivative*(value>0)


def combine(model,x,base,normalized=None):
    state=model.meta['source_spectral_mix']
    if state['steps']==0:return base
    kernel,energy=heads(model,x,normalized);return mixture(base,kernel,energy,state)[0]


def advance(model):model.meta['source_spectral_mix']['steps']+=1
