from common import *
from gas_margin_heads import raw

def geometry(x,dim):
 if dim==0:return None
 kinetic=raw(x,'split_kinetics');mean=kinetic.mean(0);scale=np.maximum(kinetic.std(0),1e-9);z=(kinetic-mean)/scale;_,u=np.linalg.eigh(z.T@z/len(z));axes=u[:,-dim:][:,::-1];projection=axes/scale[:,None];return projection,-mean@projection

def features(x,g):
 return raw(x,'normalized') if g is None else np.c_[raw(x,'normalized'),raw(x,'split_kinetics')@g[0]+g[1]]

def dist(x,c):return np.maximum(0,np.sum(x*x,axis=1)[:,None]+np.sum(c*c,axis=1)-2*x@c.T)

def fit(x,y,k,dim):
 g=geometry(x,dim);z=features(x,g);mean=z.mean(0);scale=np.maximum(z.std(0),1e-6);z=(z-mean)/scale;centers=[];variances=[];weights=[]
 classmeans=np.array([z[y==j].mean(0) for j in range(6)]);res=z-classmeans[y];pooled=np.mean(res*res,axis=0)
 for j in range(6):
  local=z[y==j];center=local[[int(dist(local,local.mean(0,keepdims=True)).argmin())]]
  while len(center)<k:center=np.r_[center,local[[int(dist(local,center).min(1).argmax())]]]
  for _ in range(12):
   lab=dist(local,center).argmin(1);updated=np.array([local[lab==a].mean(0) if (lab==a).any() else center[a] for a in range(k)])
   if np.allclose(center,updated,rtol=0,atol=1e-8):break
   center=updated
  lab=dist(local,center).argmin(1);r=local-center[lab];var=.75*np.mean(r*r,axis=0)+.25*pooled+.1
  centers.append(center);variances.append(var);weights.append((np.bincount(lab,minlength=k)+1)/(len(lab)+k))
 return dict(geometry=g,mean=mean,scale=scale,centers=np.array(centers),variance=np.array(variances),weights=np.array(weights),positive=[i for i in range(1,128,8) if x[:,i].min()>0])

def predict(x,state,nu):
 z=(features(x,state['geometry'])-state['mean'])/state['scale'];d=z.shape[1];scores=[]
 for center,var,weights in zip(state['centers'],state['variance'],state['weights']):
  delta=(z[:,None,:]-center[None,:,:]);distance=np.sum(delta*delta/var,axis=2)
  logits=-.5*(nu+d)*np.log1p(distance/nu)-.5*np.log(var).sum()+np.log(weights)[None,:]
  maximum=logits.max(1);scores.append(maximum+np.log(np.exp(logits-maximum[:,None]).sum(1)))
 scores=np.array(scores).T;scores-=scores.max(1,keepdims=True);p=np.exp(scores);p/=p.sum(1,keepdims=True)
 return p

def combine(m,x,p,state,nu,amount,gate):
 extra=predict(x,state,nu);active=np.all(x[:,state['positive']]>0,axis=1)
 if gate=='confident':active&=extra.max(1)>p.max(1)
 out=p.copy();out[active]=(1-amount)*p[active]+amount*extra[active];return out
