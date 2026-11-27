"""Compressed source-only C health prototypes without device metadata."""
import hashlib
import math
import numpy as np
NAMES=('anonymous_positions','anonymous_residuals','anonymous_norms','anonymous_basis')


def raw(model,x):
    from harness_c_v6.features import extra_features
    v=extra_features(x,'condition_sensors',model.meta['condition_state']);return v[:,21:].argmax(1),v[:,:21]


def fit_map(x,y):
    from sklearn.decomposition import PCA
    mean=x.mean(0);scale=x.std(0);keep=scale>1e-7;scale[~keep]=1.;z=((x-mean)/scale)[:,keep];bins=np.floor(y/10.).astype(int);count=np.bincount(bins);means=np.zeros((len(count),z.shape[1]));np.add.at(means,bins,z);means/=np.maximum(count,1)[:,None];noise=z-means[bins];cov=noise.T@noise/len(noise);e,u=np.linalg.eigh(cov);floor=max(np.median(e)*.1,1e-4);whitener=(u/np.sqrt(np.maximum(e,floor)))@u.T;pca=PCA(n_components=14,svd_solver='full').fit(z@whitener);matrix=whitener@pca.components_.T
    return dict(mean=mean,scale=scale,index=np.flatnonzero(keep),matrix=matrix),z@matrix


def project(x,state):return ((x-state['mean'])/state['scale'])[:,state['index']]@state['matrix']


def validate(model):
    s=model.meta['source_anonymous_health'];fields={'version','steps','ramp_epochs','fit_rows','fit_seed','maximum','temperature','positive','cap','maps','offsets'}
    if not isinstance(s,dict) or set(s)!=fields or s['version']!=1:raise ValueError('Invalid anonymous health schema')
    if any(type(s[k]) is not int or s[k]<0 for k in ('steps','ramp_epochs','fit_rows','fit_seed')) or not 1<=s['ramp_epochs']<=64 or s['fit_rows']<512 or not 0<=s['fit_seed']<2**32:raise ValueError('Invalid anonymous health age')
    for k in ('maximum','temperature','positive','cap'):
        if type(s[k]) not in (int,float) or not math.isfinite(s[k]):raise ValueError('Nonfinite anonymous health configuration')
    if not 0<s['maximum']<=1 or not 0<s['temperature']<=128 or not 0<=s['positive']<=1 or not 0<s['cap']<=60:raise ValueError('Invalid anonymous health strength')
    offsets=s['offsets']
    if not isinstance(offsets,list) or len(offsets)!=7 or offsets[0]!=0 or offsets[-1]>3072 or any(type(v) is not int for v in offsets) or any(b<=a for a,b in zip(offsets,offsets[1:])) or len(s['maps'])!=6:raise ValueError('Invalid anonymous health partitions')
    for f in s['maps']:
        if set(f)!={'mean','scale','index','matrix'}:raise ValueError('Invalid anonymous feature map')
        ix=f['index']
        if not isinstance(ix,list) or ix!=sorted(set(ix)) or any(type(v) is not int or not 0<=v<21 for v in ix):raise ValueError('Invalid anonymous feature indices')
        for k,shape in [('mean',(21,)),('scale',(21,)),('matrix',(len(ix),14))]:
            a=np.asarray(f[k],dtype=float)
            if a.shape!=shape or not np.isfinite(a).all() or (k=='scale' and np.any(a<=0)):raise ValueError('Invalid anonymous map values')
    if np.any(model.params['anonymous_norms']<0):raise ValueError('Invalid anonymous center norms')
    return dict(anonymous_positions=(offsets[-1],8),anonymous_residuals=(offsets[-1],),anonymous_norms=(offsets[-1],),anonymous_basis=(6,14,8))


def initialize(model,x,y,spec):
    if model.meta.get('source_anonymous_health') or model.meta.get('source_health'):raise ValueError('Health branch already exists')
    from sklearn.cluster import MiniBatchKMeans
    labels,values=raw(model,x);pred=model.predict(x);seed=spec.get('seed',42);s=dict(version=1,steps=0,ramp_epochs=8,fit_rows=len(y),fit_seed=seed,maximum=spec.get('maximum',.5),temperature=1.,positive=spec.get('positive',.25),cap=30.,maps=[],offsets=[0]);positions=[];residuals=[];norms=[];bases=[]
    for group in range(6):
        mask=labels==group;f,z=fit_map(values[mask],y[mask]);km=MiniBatchKMeans(n_clusters=512,random_state=seed,n_init=3,batch_size=2048,max_iter=100).fit(np.c_[z,y[mask]/10.]);cl=km.labels_;mass=np.bincount(cl,minlength=512);use=mass>0;ref=np.zeros((512,14));res=np.zeros(512);np.add.at(ref,cl,z);np.add.at(res,cl,y[mask]-pred[mask]);ref=ref[use]/mass[use,None];res=res[use]/mass[use];_,_,vt=np.linalg.svd(ref,full_matrices=False);basis=vt[:8].T
        positions.append(ref@basis);norms.append((ref*ref).sum(1));residuals.append(res);bases.append(basis);s['maps'].append({k:v.tolist() for k,v in f.items()});s['offsets'].append(s['offsets'][-1]+len(ref))
    model.meta['source_anonymous_health']=s
    for key,value in zip(NAMES,[np.concatenate(positions),np.concatenate(residuals),np.concatenate(norms),np.asarray(bases)]):model.params[key]=value;model.first[key]=np.zeros_like(value);model.second[key]=np.zeros_like(value)
    model.meta['parameter_count']=sum(v.size for v in model.params.values());model.validate()


def residual(model,x):
    s=model.meta['source_anonymous_health'];labels,values=raw(model,x);result=np.zeros(len(x))
    for group in range(6):
        ids=np.flatnonzero(labels==group)
        if not len(ids):continue
        f={k:np.asarray(v) for k,v in s['maps'][group].items()};q=project(values[ids],f);lo,hi=s['offsets'][group:group+2];centers=model.params['anonymous_positions'][lo:hi];norm=model.params['anonymous_norms'][lo:hi];target=model.params['anonymous_residuals'][lo:hi];basis=model.params['anonymous_basis'][group]
        for start in range(0,len(ids),1024):
            query=q[start:start+1024];dist=np.maximum(0,(query*query).sum(1)[:,None]+norm[None,:]-2*(query@basis)@centers.T);k=min(128,len(centers));ix=np.argpartition(dist,k-1,axis=1)[:,:k];d=np.take_along_axis(dist,ix,axis=1);logw=-.5*(d-d.min(1,keepdims=True))/s['temperature'];w=np.exp(logw);w/=w.sum(1,keepdims=True);result[ids[start:start+1024]]=(w*target[ix]).sum(1)
    result=s['cap']*np.tanh(result/s['cap']);return np.where(result>0,result*s['positive'],result)


def training_residual(model,x):
    digest=hashlib.sha256(x.tobytes()).hexdigest();cache=getattr(model,'_anonymous_health_cache',None)
    if cache is None or cache[0]!=digest:model._anonymous_health_cache=(digest,residual(model,x))
    return model._anonymous_health_cache[1]


def strength(model):
    s=model.meta['source_anonymous_health'];return s['maximum']*min(1.,s['steps']/s['ramp_epochs'])


def combine(model,x,base):
    a=strength(model);return np.maximum(0.,base+a*residual(model,x)) if a else base


def advance(model):model.meta['source_anonymous_health']['steps']+=1
