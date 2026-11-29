from common import *
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
from source_baseline_recovery import analyze
import c_noise_adapter as ca
m,read,folder=load('C');ref=sr.reference_model(m,m.meta['input_alignment']['identity_model']);clean=read('clean','train');tr=read('noise','train');vi=m.meta['source_support_guard']['condition']['sensor_indices'];means=np.asarray(m.meta['source_support_guard']['condition']['sensor_mean']);scale=np.maximum(clean['x'][:,vi].std(0),1e-7);constant=np.asarray(m.meta['source_baseline_recovery']['constant_mask']);state=m.meta['input_alignment']['inactive_adapter']

def fit_prior():
 labels=analyze(m,clean['x'])[0];z=(clean['x'][:,vi]-means[labels])/scale;groups=[]
 for k in range(6):
  active=np.flatnonzero(~constant[k]);a=z[labels==k][:,active];norm=np.maximum(a.std(0),1e-5)
  with threadpool_limits(limits=1):est=KMeans(n_clusters=32,n_init=2,random_state=670111).fit(a/norm)
  centers=np.array([a[est.labels_==j].mean(0) for j in range(32)]);weights=np.bincount(est.labels_,minlength=32)/len(a);residual=a-centers[est.labels_];cov=residual.T@residual/len(a)
  groups.append(dict(active=active.tolist(),centers=centers.tolist(),weights=weights.tolist(),covariance=cov.tolist()))
 return dict(groups=groups,scale=scale.tolist(),seed=670111)

def restore(x,prior,tau):
 lab=analyze(m,x)[0];z=(x[:,vi]-means[lab])/np.asarray(prior['scale']);out=np.zeros_like(z);distance=np.zeros(len(x))
 for k,g in enumerate(prior['groups']):
  ix=np.flatnonzero(lab==k);active=g['active'];a=z[ix][:,active];centers=np.asarray(g['centers']);cov=np.asarray(g['covariance']);precision=np.linalg.inv(cov+tau*tau*np.eye(len(active)));delta=a[:,None]-centers[None];projected=delta@precision;dist=np.sum(delta*projected,2);logw=-.5*dist+np.log(np.asarray(g['weights']));logw-=logw.max(1)[:,None];w=np.exp(logw);w/=w.sum(1)[:,None];out[np.ix_(ix,active)]=a-tau*tau*np.sum(w[:,:,None]*projected,1);distance[ix]=dist.min(1)+np.sum(z[ix][:,constant[k]]**2,1)/(tau*tau)
 fixed=x.copy();fixed[:,vi]=out*np.asarray(prior['scale'])+means[lab];return fixed,distance

if __name__=='__main__':
 prior=fit_prior();(O/'C-packed-prior32.json').write_text(json.dumps(prior));print('PRIOR',expert.geometry_count(prior,set()),[len(g['active']) for g in prior['groups']],flush=True)
 val=read('noise','validation');p=m.predict(val['x']);parent=metric(val['y'],p);records=[]
 for tau in (.01,.02,.03,.05,.08):
  _,d=restore(tr['x'],prior,tau);limit=float(np.quantile(d,.99));fixed,d=restore(val['x'],prior,tau);target=ref.predict(fixed);use=(sr.route_indices(m,val['x'])<0)&ca.features(m,val['x'],p,state)[1]&(d<=limit)
  for direction in ('both','negative','positive'):
   delta=target-p if direction=='both' else np.minimum(target-p,0) if direction=='negative' else np.maximum(target-p,0)
   for amount in (.25,.5,.75):
    q=np.maximum(np.where(use,p+amount*delta,p),0);metrics=metric(val['y'],q);records.append(dict(tau=tau,limit=limit,direction=direction,amount=amount,metrics=metrics,allowed=all(metrics[k]<=parent[k]+1e-10 for k in parent) and metrics['rmse']<parent['rmse']-.001))
 good=sorted([r for r in records if r['allowed']],key=lambda r:r['metrics']['rmse']);print('PARENT',parent,'GOOD',good[:8],flush=True)
 (O/'C-packed-prior32-screen.json').write_text(json.dumps(dict(parent=parent,choices=records),indent=2))
