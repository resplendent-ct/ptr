from common import *
from unittest.mock import patch
m,read,folder=load('B');state=dn.state_of(m);va=read('noise','validation');y=va['y'];base=m.predict(va['x']);parent=metric(y,base);original=dn.posterior

def tempered(model,x,tau,repair=False,*,temperature=1.,prior=1.):
 s=model.meta['source_denoising'];z=(x-np.asarray(s['mean']))/np.asarray(s['scale']);centers=np.asarray(s['centers']);var=np.asarray(s['variance']);total=var+tau*tau
 delta=z[:,None,:]-centers[None,:,:];distance=np.sum(delta*delta/total[None,:,:],axis=2)
 logp=-.5*(distance+np.log(total).sum(1))/temperature+prior*np.log(np.asarray(s['weights']));mx=logp.max(1);w=np.exp(logp-mx[:,None]);norm=w.sum(1);ll=mx+np.log(norm)
 if not repair:return ll,distance.min(1)
 w/=norm[:,None];fixed=centers[None,:,:]+delta*var[None,:,:]/total[None,:,:];fixed=np.sum(w[:,:,None]*fixed,axis=1)*np.asarray(s['scale'])+np.asarray(s['mean']);return fixed,ll,distance.min(1)

if __name__=='__main__':
 records=[]
 for temperature in (.25,.5,.75,1.,1.5,2.,4.):
  for prior in (0.,.5,1.):
   def fn(model,x,tau,repair=False):return tempered(model,x,tau,repair,temperature=temperature,prior=prior)
   with patch.object(dn,'posterior',fn):pred=m.predict(va['x'])
   val=metric(y,pred);allowed=all(val[k]<=parent[k]+1e-9 for k in parent) and val['rmse']<parent['rmse']-.001
   records.append(dict(temperature=temperature,prior=prior,metrics=val,allowed=allowed))
 print('PARENT',parent,flush=True);good=sorted([r for r in records if r['allowed']],key=lambda r:r['metrics']['rmse']);print('GOOD',good,flush=True)
 (O/'B-temperature-screen.json').write_text(json.dumps(dict(parent=parent,choices=records),indent=2))
