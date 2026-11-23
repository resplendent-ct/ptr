"""Source-unit denoising and compact current-input health prototypes."""
import hashlib
import math
import numpy as np
NAMES=('health_positions','health_residuals','health_priors')

def fit_map(x,y,units,dimensions):
    from sklearn.decomposition import PCA
    mean=x.mean(0);scale=x.std(0);keep=scale>1e-7;scale[~keep]=1.;z=((x-mean)/scale)[:,keep];dif=[]
    for g in np.unique(units):
        ids=np.flatnonzero(units==g);ids=ids[np.argsort(y[ids])];delta=np.diff(y[ids]);select=(delta>0)&(delta<=20)
        if select.any():dif.append(np.diff(z[ids],axis=0)[select])
    dif=np.concatenate(dif);cov=.5*dif.T@dif/len(dif);e,u=np.linalg.eigh(cov);floor=max(np.median(e)*.1,1e-4);whitener=(u/np.sqrt(np.maximum(e,floor)))@u.T
    noise=z@whitener;n=min(dimensions,noise.shape[1]);pca=PCA(n_components=n,svd_solver='full').fit(noise);matrix=whitener@pca.components_.T
    return dict(mean=mean,scale=scale,index=np.flatnonzero(keep),matrix=matrix),z@matrix


def project(x,state):return ((x-state['mean'])/state['scale'])[:,state['index']]@state['matrix']


def references(z,y,u,res,width,maximum):
    from sklearn.cluster import MiniBatchKMeans
    keys,inv=np.unique(np.c_[u,np.floor(y/width).astype(int)],axis=0,return_inverse=True);n=np.bincount(inv);x=np.zeros((len(n),z.shape[1]));target=np.zeros(len(n));residual=np.zeros(len(n))
    np.add.at(x,inv,z);np.add.at(target,inv,y);np.add.at(residual,inv,res);x/=n[:,None];target/=n;residual/=n
    component_count=np.bincount(keys[:,0])[keys[:,0]].astype(float)
    prior=1/np.sqrt(component_count)
    if len(n)>maximum:
        km=MiniBatchKMeans(n_clusters=maximum,random_state=42,n_init=3,batch_size=2048,max_iter=100).fit(x,sample_weight=prior);labels=km.labels_;mass=np.bincount(labels,weights=prior,minlength=maximum);use=mass>0
        means=np.zeros((maximum,z.shape[1]));targets=np.zeros(maximum);residuals=np.zeros(maximum)
        np.add.at(means,labels,prior[:,None]*x);np.add.at(targets,labels,prior*target);np.add.at(residuals,labels,prior*residual)
        x=means[use]/mass[use,None];target=targets[use]/mass[use];residual=residuals[use]/mass[use];prior=mass[use]
    return dict(x=x,target=target,residual=residual,prior=prior)


def raw(model,x):
    from harness_c_v6.features import extra_features
    v=extra_features(x,'condition_sensors',model.meta['condition_state'])
    return v[:,21:].argmax(1),v[:,:21]


def validate(model):
    s=model.meta['source_health'];keys={'version','steps','ramp_epochs','maximum','strength','cap','temperature','prior_power','dimensions','width','fit_rows','maps','offsets'}
    if not isinstance(s,dict) or set(s)!=keys or s['version']!=1:raise ValueError('Invalid health prototype schema')
    for key in ('steps','ramp_epochs','dimensions','fit_rows'):
        if type(s[key]) is not int or s[key]<0:raise ValueError('Invalid prototype integer')
    if not 1<=s['ramp_epochs']<=64 or not 1<=s['dimensions']<=21 or not s['fit_rows']:raise ValueError('Invalid prototype architecture')
    for key in ('maximum','strength','cap','temperature','prior_power','width'):
        if type(s[key]) not in (int,float) or not math.isfinite(s[key]):raise ValueError('Nonfinite prototype configuration')
    if not 0<s['maximum']<=1 or not 0<s['cap']<=60 or not 0<s['temperature']<=128 or s['prior_power'] not in (0.,1.) or not 1<=s['width']<=120 or not math.isclose(s['strength'],s['maximum']*min(1.,s['steps']/s['ramp_epochs']),abs_tol=1e-12):raise ValueError('Invalid prototype mixture')
    offsets=s['offsets']
    if not isinstance(offsets,list) or len(offsets)!=7 or offsets[0]!=0 or any(type(v) is not int for v in offsets) or any(b<=a for a,b in zip(offsets,offsets[1:])) or offsets[-1]>3072 or len(s['maps'])!=6:raise ValueError('Invalid prototype partitions')
    for f in s['maps']:
        if set(f)!={'mean','scale','index','matrix'}:raise ValueError('Invalid prototype feature map')
        ix=f['index']
        if not isinstance(ix,list) or ix!=sorted(set(ix)) or any(type(v) is not int or not 0<=v<21 for v in ix):raise ValueError('Invalid feature indices')
        for key,shape in [('mean',(21,)),('scale',(21,)),('matrix',(len(ix),s['dimensions']))]:
            a=np.asarray(f[key],dtype=float)
            if a.shape!=shape or not np.isfinite(a).all() or (key=='scale' and np.any(a<=0)):raise ValueError('Invalid prototype scaler')
    if np.any(model.params['health_priors']<=0):raise ValueError('Invalid prototype priors')
    return dict(health_positions=(offsets[-1],s['dimensions']),health_residuals=(offsets[-1],),health_priors=(offsets[-1],))


def residual(model,x):
    labels,values=raw(model,x);s=model.meta['source_health'];result=np.zeros(len(x))
    for group in range(6):
        ids=np.flatnonzero(labels==group)
        if not len(ids):continue
        f={k:np.asarray(v) for k,v in s['maps'][group].items()};query=project(values[ids],f);lo,hi=s['offsets'][group:group+2];ref=model.params['health_positions'][lo:hi];targets=model.params['health_residuals'][lo:hi];priors=model.params['health_priors'][lo:hi]
        for start in range(0,len(ids),1024):
            q=query[start:start+1024];distance=np.maximum(0.,np.square(q).sum(1)[:,None]+np.square(ref).sum(1)[None,:]-2*q@ref.T);k=min(128,len(ref));ix=np.argpartition(distance,k-1,axis=1)[:,:k];dist=np.take_along_axis(distance,ix,axis=1)
            logw=-.5*(dist-dist.min(1,keepdims=True))/s['temperature']+s['prior_power']*np.log(priors[ix]);logw-=logw.max(1,keepdims=True);w=np.exp(logw);w/=w.sum(1,keepdims=True);result[ids[start:start+1024]]=np.sum(w*targets[ix],axis=1)
    return s['cap']*np.tanh(result/s['cap'])


def training_residual(model,x):
    digest=hashlib.sha256(x.tobytes()).hexdigest();cache=getattr(model,'_health_cache',None)
    if cache is None or cache[0]!=digest:model._health_cache=(digest,residual(model,x))
    return model._health_cache[1]


def combine(model,x,base):
    s=model.meta['source_health']
    return np.maximum(0.,base+s['strength']*residual(model,x)) if s['strength'] else base


def advance(model):
    s=model.meta['source_health'];s['steps']+=1;s['strength']=s['maximum']*min(1.,s['steps']/s['ramp_epochs'])


def initialize(model,data,spec):
    if model.meta.get('source_health') or not data.get('group_membership_known'):raise ValueError('Health prototypes need explicit source device membership')
    x=data['x'];y=data['y'];p=model.predict(x);labels,values=raw(model,x)
    if set(np.unique(labels))!=set(range(6)):raise ValueError('All six source operating conditions are required')
    state=dict(version=1,steps=0,ramp_epochs=8,maximum=spec.get('strength',1.),strength=0.,cap=30.,temperature=4.,prior_power=0.,dimensions=8,width=20.,fit_rows=len(y),maps=[],offsets=[0]);positions=[];targets=[];priors=[]
    for group in range(6):
        mask=labels==group;units=np.unique(data['groups'][mask],return_inverse=True)[1];f,z=fit_map(values[mask],y[mask],units,8);ref=references(z,y[mask],units,y[mask]-p[mask],20.,512)
        state['maps'].append({k:v.tolist() for k,v in f.items()});state['offsets'].append(state['offsets'][-1]+len(ref['x']));positions.append(ref['x']);targets.append(ref['residual']);priors.append(ref['prior'])
    model.meta['source_health']=state
    for name,value in zip(NAMES,[np.concatenate(positions),np.concatenate(targets),np.concatenate(priors)]):model.params[name]=value;model.first[name]=np.zeros_like(value);model.second[name]=np.zeros_like(value)
    model.meta['parameter_count']=sum(v.size for v in model.params.values());model.validate()


