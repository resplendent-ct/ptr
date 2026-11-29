"""Source-label Gaussian class distributions over fixed kinetic geometry.

The inherited model and optimizer are preserved. A new branch starts at zero
effect, then updates class moments by damped source-only sufficient statistics.
Its PCA/scalers remain fixed across continuation. No query-batch adaptation.
"""
import math
import numpy as np
from gas_margin_heads import raw

SHAPES={'agd_projection':(96,12),'agd_offset':(12,),'agd_center':(28,),'agd_scale':(28,),
        'agd_means':(6,28),'agd_covariance':(168,28),'agd_precision':(168,28),'agd_logdet':(6,)}
NAMES=tuple(SHAPES)

def features(model,x):
 p=model.params;v=np.c_[raw(x,'normalized'),raw(x,'split_kinetics')@p['agd_projection']+p['agd_offset']]
 return (v-p['agd_center'])/p['agd_scale']

def moments(z,y):
 means=np.asarray([z[y==k].mean(0) for k in range(6)]);res=z-means[y];pooled=res.T@res/len(res)
 cov=np.asarray([.9*(res[y==k].T@res[y==k]/np.count_nonzero(y==k))+.1*pooled+.1*np.eye(28) for k in range(6)])
 return means,cov

def initialize(model,x,y):
 if model.meta.get('a_source_distribution'):return
 if not model.meta.get('a_margin_guard') or not model.meta.get('source_gas_pairs') or model.meta.get('input_alignment') or x.shape[1]!=128 or min(np.bincount(y,minlength=6))<8:raise ValueError('Source distribution prerequisites missing')
 kinetic=raw(x,'split_kinetics');mean=kinetic.mean(0);scale=kinetic.std(0);scale[scale<1e-12]=1.;z=(kinetic-mean)/scale;center=z.mean(0);z-=center;_,u=np.linalg.eigh(z.T@z/len(z));axes=u[:,-12:][:,::-1];projection=axes/scale[:,None];offset=-mean@projection-center@axes
 v=np.c_[raw(x,'normalized'),kinetic@projection+offset];vmean=v.mean(0);vscale=v.std(0);vscale[vscale<1e-12]=1.;means,cov=moments((v-vmean)/vscale,y)
 values=[projection,offset,vmean,vscale,means,cov.reshape(168,28),np.linalg.inv(cov).reshape(168,28),np.linalg.slogdet(cov)[1]]
 for name,value in zip(NAMES,values):
  model.params[name]=np.asarray(value,dtype=np.float64);model.first[name]=np.zeros_like(value);model.second[name]=np.zeros_like(value)
 model.meta['a_source_distribution']=dict(version=1,steps=0,ramp_epochs=8,maximum=.25,damping=.25,fit_rows=len(y),positive_indices=[j for j in range(1,128,8) if x[:,j].min()>0],optimizer='damped_source_class_moments')
 model.meta['parameter_count']=sum(v.size for v in model.params.values());model.validate()

def validate(model):
 s=model.meta['a_source_distribution'];fields={'version','steps','ramp_epochs','maximum','damping','fit_rows','positive_indices','optimizer'}
 if not isinstance(s,dict) or set(s)!=fields or s['version']!=1 or s['optimizer']!='damped_source_class_moments' or not model.meta.get('source_gas_pairs'):raise ValueError('Invalid source distribution schema')
 if any(type(s[k]) is not int or s[k]<0 for k in ('steps','ramp_epochs','fit_rows')) or s['ramp_epochs']!=8 or s['fit_rows']<512 or s['maximum']!=.25 or s['damping']!=.25:raise ValueError('Invalid source distribution update')
 ix=s['positive_indices']
 if not isinstance(ix,list) or ix!=sorted(set(ix)) or any(type(j) is not int or j not in range(1,128,8) for j in ix):raise ValueError('Invalid source distribution support')
 for name,shape in SHAPES.items():
  a=model.params.get(name)
  if a is None or a.shape!=shape or not np.isfinite(a).all():raise ValueError('Invalid source distribution parameter')
 cov=model.params['agd_covariance'].reshape(6,28,28);pr=model.params['agd_precision'].reshape(6,28,28)
 if np.any(model.params['agd_scale']<=0) or not np.allclose(cov,cov.transpose(0,2,1),rtol=0,atol=1e-10) or np.linalg.eigvalsh(cov).min()<=0 or not np.allclose(cov@pr,np.eye(28),rtol=1e-8,atol=1e-8) or not np.allclose(np.linalg.slogdet(cov)[1],model.params['agd_logdet'],rtol=1e-10,atol=1e-10):raise ValueError('Invalid source class covariance')
 return SHAPES.copy()

def advance(model,x,y):
 s=model.meta['a_source_distribution'];z=features(model,x)
 if min(np.bincount(y,minlength=6))<8:return
 means,cov=moments(z,y);p=model.params;rate=s['damping'];p['agd_means']=(1-rate)*p['agd_means']+rate*means;value=(1-rate)*p['agd_covariance'].reshape(6,28,28)+rate*cov;p['agd_covariance']=value.reshape(168,28);p['agd_precision']=np.linalg.inv(value).reshape(168,28);p['agd_logdet']=np.linalg.slogdet(value)[1];s['steps']+=1;s['fit_rows']=len(y)

def combine(model,x,base):
 s=model.meta['a_source_distribution'];amount=s['maximum']*min(1.,s['steps']/s['ramp_epochs'])
 if amount==0:return base
 mask=np.all(x[:,s['positive_indices']]>0,axis=1)
 if not mask.any():return base
 p=model.params;z=features(model,x[mask]);prec=p['agd_precision'].reshape(6,28,28);scores=np.stack([-.5*(np.sum(((z-mu)@pr)*(z-mu),axis=1)+det) for mu,pr,det in zip(p['agd_means'],prec,p['agd_logdet'])],axis=1);scores-=scores.max(1,keepdims=True);prob=np.exp(scores);prob/=prob.sum(1,keepdims=True);value=base.copy();value[mask]=(1-amount)*base[mask]+amount*prob;return value
