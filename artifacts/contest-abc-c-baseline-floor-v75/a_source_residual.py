"""Compact source-only residual logistic correction over inherited probabilities.

The projection stays fixed; source class prototypes and residual coefficients
continue by damped updates after real backbone epochs. Sparse classes retain
the inherited decision. No validation labels or query-batch adaptation fit it.
"""
import numpy as np
from gas_margin_heads import raw

SHAPES={'ars_projection':(96,8),'ars_offset':(8,),'ars_mean':(24,),'ars_scale':(24,),
        'ars_centers':(24,24),'ars_variance':(6,24),'ars_coef':(49,6),'ars_allowed':(432,),'ars_support_limit':(1,)}
NAMES=tuple(SHAPES)

def distances(x,c):return np.maximum(0,(x*x).sum(1)[:,None]+(c*c).sum(1)[None,:]-2*x@c.T)
def softmax(value):
 value=value-value.max(1,keepdims=True);p=np.exp(value);return p/p.sum(1,keepdims=True)
def features(model,x):
 p=model.params;v=np.c_[raw(x,'normalized'),raw(x,'split_kinetics')@p['ars_projection']+p['ars_offset']]
 return (v-p['ars_mean'])/p['ars_scale']
def source_prototypes(z,y,previous=None):
 means=np.asarray([z[y==j].mean(0) for j in range(6)]);res=z-means[y];pooled=np.mean(res*res,axis=0);centers=[];variances=[]
 for j in range(6):
  local=z[y==j]
  if previous is None:
   center=local[[int(distances(local,local.mean(0,keepdims=True)).argmin())]]
   while len(center)<4:center=np.r_[center,local[[int(distances(local,center).min(1).argmax())]]]
  else:center=previous[j].copy()
  for _ in range(12):
   label=distances(local,center).argmin(1);updated=np.asarray([local[label==a].mean(0) if np.any(label==a) else center[a] for a in range(4)])
   if np.allclose(center,updated,rtol=0,atol=1e-8):break
   center=updated
  label=distances(local,center).argmin(1);r=local-center[label];centers.append(center);variances.append(.75*np.mean(r*r,axis=0)+.25*pooled+.1)
 return np.asarray(centers),np.asarray(variances)

def initialize(model,x,y):
 if model.meta.get('a_source_residual'):return
 if not model.meta.get('gas_margin_heads') or model.meta.get('input_alignment') or x.shape[1]!=128 or len(y)<512 or min(np.bincount(y,minlength=6))<8:raise ValueError('Source residual prerequisites missing')
 kinetic=raw(x,'split_kinetics');mean=kinetic.mean(0);scale=np.maximum(kinetic.std(0),1e-9);z=(kinetic-mean)/scale;_,u=np.linalg.eigh(z.T@z/len(z));axes=u[:,-8:][:,::-1];projection=axes/scale[:,None];offset=-mean@projection
 v=np.c_[raw(x,'normalized'),kinetic@projection+offset];mean=v.mean(0);scale=np.maximum(v.std(0),1e-6);centers,var=source_prototypes((v-mean)/scale,y)
 values=[projection,offset,mean,scale,centers.reshape(24,24),var,np.zeros((49,6)),np.zeros(432),np.ones(1)]
 for name,value in zip(NAMES,values):
  model.params[name]=np.asarray(value,dtype=np.float64);model.first[name]=np.zeros_like(value);model.second[name]=np.zeros_like(value)
 model.meta['a_source_residual']=dict(version=3,support_quantile=.9,risk_gate='source_pair_two_se_8',steps=0,ramp_epochs=8,damping=.25,ridge=.01,fit_rows=len(y),class_counts=np.bincount(y,minlength=6).tolist(),positive_indices=[j for j in range(1,128,8) if x[:,j].min()>0],optimizer='damped_source_offset_logistic',minimum_class_support=100)
 model.params['ars_support_limit'][0]=max(1e-12,float(np.quantile(support_distance(model,x),.9)))
 model.meta['parameter_count']=sum(v.size for v in model.params.values());model.validate()

def basis(model,x):
 z=features(model,x);p=model.params;columns=[np.ones((len(z),1)),np.clip(z,-8,8)]
 for center,var in zip(p['ars_centers'].reshape(6,4,24),p['ars_variance']):
  distance=np.sum((z[:,None,:]-center[None,:,:])**2/var,axis=2)/24.;columns.append(np.exp(-distance*.5))
 return np.concatenate(columns,axis=1)

def advance(model,x,y):
 from scipy.optimize import minimize
 s=model.meta['a_source_residual'];counts=np.bincount(y,minlength=6)
 if counts.min()<8:return
 p=model.params;rate=s['damping'];centers,var=source_prototypes(features(model,x),y,p['ars_centers'].reshape(6,4,24));p['ars_centers']=(1-rate)*p['ars_centers']+rate*centers.reshape(24,24);p['ars_variance']=(1-rate)*p['ars_variance']+rate*var
 phi=basis(model,x);logits=np.log(np.clip(model._predict_without_source_residual(x),1e-8,1));target=np.eye(6)[y];ridge=s['ridge']
 def objective(value):
  w=value.reshape(49,6);pred=softmax(logits+phi@w);loss=-np.mean(np.sum(target*np.log(np.maximum(pred,1e-12)),axis=1))+.5*ridge*np.sum(w*w);gradient=phi.T@(pred-target)/len(y)+ridge*w
  return float(loss),gradient.ravel()
 result=minimize(objective,p['ars_coef'].ravel().copy(),jac=True,method='L-BFGS-B',options=dict(maxiter=120,ftol=1e-10,gtol=1e-7))
 # Failed numerical optimization never changes coefficients or advances the ramp.
 if not result.success or not np.isfinite(result.fun) or not np.isfinite(result.x).all():raise ValueError('Source residual optimization did not converge')
 p['ars_coef']=(1-rate)*p['ars_coef']+rate*result.x.reshape(49,6);s['steps']+=1;s['class_counts']=counts.tolist();s['fit_rows']=len(y)
 if s['version']>=2:
  base=model._predict_without_source_residual(x);candidate=ungated_candidate(model,x,base);code=gate_indices(model,x,base,candidate);old=base.argmax(1);new=candidate.argmax(1);wins=np.bincount(code,weights=(new==y)&(old!=y),minlength=432);losses=np.bincount(code,weights=(old==y)&(new!=y),minlength=432);events=wins+losses
  p['ars_allowed']=((events>=8)&((wins-losses)>=2*np.sqrt(events))).astype(float)
 if s['version']>=3:p['ars_support_limit'][0]=max(1e-12,float(np.quantile(support_distance(model,x),s['support_quantile'])))

def ungated_candidate(model,x,base):
 s=model.meta['a_source_residual'];amount=min(1.,s['steps']/s['ramp_epochs'])
 if amount==0:return base
 active=np.all(x[:,s['positive_indices']]>0,axis=1)
 if not np.any(active):return base
 values=base[active];candidate=softmax(np.log(np.clip(values,1e-8,1))+amount*basis(model,x[active])@model.params['ars_coef']);protected=np.asarray(s['class_counts'])<s['minimum_class_support'];hold=protected[values.argmax(1)]|protected[candidate.argmax(1)];candidate[hold]=values[hold];out=base.copy();out[active]=candidate;return out

def gate_indices(model,x,base,candidate):
 old=base.argmax(1);new=candidate.argmax(1);z=features(model,x);center=model.params['ars_centers'].reshape(6,4,24)[old];var=model.params['ars_variance'][old];cluster=np.sum((z[:,None,:]-center)**2/var[:,None,:],axis=2).argmin(1);two=np.partition(base,-2,axis=1)[:,-2:];gap=two.max(1)-two.min(1);confidence=np.searchsorted([.2,.5],gap)
 return ((old*4+cluster)*6+new)*3+confidence

def support_distance(model,x):
 z=features(model,x);c=model.params['ars_centers'].reshape(6,4,24);v=model.params['ars_variance']
 return np.min(np.sum((z[:,None,None,:]-c[None,:,:,:])**2/v[None,:,None,:],axis=3)/24.,axis=(1,2))

def combine(model,x,base):
 candidate=ungated_candidate(model,x,base)
 if model.meta['a_source_residual']['version']==1 or candidate is base:return candidate
 code=gate_indices(model,x,base,candidate);allowed=model.params['ars_allowed'][code]>0
 if model.meta['a_source_residual']['version']>=3:allowed &= support_distance(model,x)<=model.params['ars_support_limit'][0]
 return np.where(allowed[:,None],candidate,base)

def validate(model):
 s=model.meta['a_source_residual'];fields={'version','steps','ramp_epochs','damping','ridge','fit_rows','class_counts','positive_indices','optimizer','minimum_class_support'}
 if not isinstance(s,dict):raise ValueError('Invalid source residual schema')
 if s.get('version',0)>=2:fields.add('risk_gate')
 if s.get('version')==3:fields.add('support_quantile')
 if not isinstance(s,dict) or set(s)!=fields or s['version'] not in (1,2,3) or (s['version']>=2 and s['risk_gate']!='source_pair_two_se_8') or s['optimizer']!='damped_source_offset_logistic' or not model.meta.get('gas_margin_heads'):raise ValueError('Invalid source residual schema')
 if any(type(s[k]) is not int or s[k]<0 for k in ['steps','ramp_epochs','fit_rows']) or s['ramp_epochs']!=8 or s['damping']!=.25 or s['ridge']!=.01 or s['minimum_class_support']!=100 or s['fit_rows']<512:raise ValueError('Invalid source residual update')
 counts=s['class_counts'];ix=s['positive_indices']
 if not isinstance(counts,list) or len(counts)!=6 or any(type(v) is not int or v<8 for v in counts) or sum(counts)!=s['fit_rows']:raise ValueError('Invalid source residual support')
 if not isinstance(ix,list) or ix!=sorted(set(ix)) or any(type(j) is not int or j not in range(1,128,8) for j in ix):raise ValueError('Invalid source residual coordinates')
 shapes={k:v for k,v in SHAPES.items() if (k!='ars_allowed' or s['version']>=2) and (k!='ars_support_limit' or s['version']>=3)}
 for name,shape in shapes.items():
  value=model.params.get(name)
  if value is None or value.shape!=shape or not np.isfinite(value).all():raise ValueError('Invalid source residual parameters')
 if np.any(model.params['ars_scale']<=0) or np.any(model.params['ars_variance']<.1-1e-12):raise ValueError('Invalid source residual geometry')
 if s['version']>=2 and not np.isin(model.params['ars_allowed'],[0.,1.]).all():raise ValueError('Invalid source risk gate')
 if s['version']==3 and (s['support_quantile']!=.9 or model.params['ars_support_limit'][0]<=0):raise ValueError('Invalid source support limit')
 return shapes
