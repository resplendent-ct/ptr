from common import *
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
import stage_recovery as sr,source_denoising as dn
from source_life_risk import heads
P=ROOT/'output/supported_adaptation_v62_20261129';run=json.loads((P/'sdk-supported-adaptation-v62-B-linux-final/report.json').read_text());m=app.backend('B').load(ROOT/run['rounds'][-1]['checkpoint']);_,_,b,data=load('B');tr=data['train'];ref=sr.reference_without_expert(m,m.meta['input_alignment']);no=copy.deepcopy(m);state=no.meta['input_alignment'].pop('inactive_denoiser');mu=np.asarray(m.meta['source_denoising']['mean']);sd=np.asarray(m.meta['source_denoising']['scale']);z=(tr['x']-mu)/sd;models=[]
for k in (32,64,128):
 with threadpool_limits(limits=1):km=KMeans(n_clusters=k,n_init=3,random_state=630801).fit(z)
 centers=[];var=[];weights=[]
 for j in range(k):
  q=z[km.labels_==j];centers.append(q.mean(0));var.append(np.maximum(q.var(0),1e-6));weights.append(len(q)/len(z))
 models.append((k,np.asarray(centers),np.asarray(var),np.asarray(weights)))
 np.savez(OUT/f'B-dense-prior-{k}.npz',centers=centers,variance=var,weights=weights)
results=[]
for suffix in ('linux-development6','linux-final'):
 d=app.rows_data([json.loads(l) for l in (P/f'sdk-supported-adaptation-v62-B-{suffix}'/'noise/validation.jsonl').read_text().splitlines()],m);x=d['x'];y=d['y'];short=y<=30;p=no.predict(x);parent=m.predict(x);raw=ref._predict_native(x);inactive=sr.route_indices(m,x)<0
 for k,centers,var,weights in models:
  temp=copy.deepcopy(m);temp.meta['source_denoising'].update(centers=centers.tolist(),variance=var.tolist(),weights=weights.tolist())
  for tau in (.01,.03,.06,.1,.2):
   fixed,_,_=dn.posterior(temp,x,tau,True);denoised=ref._predict_native(fixed);lin,quad,_=heads(ref,fixed)
   for amount in (.5,1.):
    proposed=np.where(inactive,p+amount*(denoised-p),p)
    for mode,prob in [('none',lin*0),('maximum',np.maximum(lin,quad))]:
     for threshold in (.1,.5,.9):
      use=(prob>=threshold)&inactive&(raw<=1000);pred=np.where(use,np.minimum(proposed,raw),proposed);cfg=dict(k=k,tau=tau,amount=amount,mode=mode,threshold=threshold);results.append(dict(suffix=suffix,config=cfg,parent=metrics(y,parent),candidate=metrics(y,pred),short_reference=metrics(y[short],raw[short]),short_candidate=metrics(y[short],pred[short])))
 print('DONE',suffix,flush=True)
(OUT/'B-dense-prior-screen.json').write_text(json.dumps(results,indent=2))
for suffix in ('linux-development6','linux-final'):
 rs=[r for r in results if r['suffix']==suffix];good=[r for r in rs if all(r['short_candidate'][k]<=r['short_reference'][k] for k in ('rmse','mae'))]
 print('FEASIBLE',suffix,len(good),flush=True)
 for r in sorted(good or rs,key=lambda r:r['candidate']['rmse'])[:8]:print(r,flush=True)
