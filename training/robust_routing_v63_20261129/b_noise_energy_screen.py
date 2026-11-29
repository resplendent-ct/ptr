from common import *
import stage_recovery as sr,source_denoising as dn
from source_life_risk import heads

def energy(model,x,tau):
 scale=np.asarray(model.meta['source_denoising']['scale']);variance=tau*tau*scale*scale;result=[]
 for offset in (0,17):
  a,d,e,c,b,f=[offset+j for j in (3,5,8,9,11,12)];r=np.stack((x[:,a]*x[:,b]-x[:,c],x[:,d]*x[:,e]-x[:,c],x[:,f]*x[:,e]-x[:,b]),axis=1);cov=np.zeros((len(x),3,3))
  cov[:,0,0]=x[:,a]**2*variance[b]+x[:,b]**2*variance[a]+variance[c]+variance[a]*variance[b]
  cov[:,1,1]=x[:,d]**2*variance[e]+x[:,e]**2*variance[d]+variance[c]+variance[d]*variance[e]
  cov[:,2,2]=x[:,f]**2*variance[e]+x[:,e]**2*variance[f]+variance[b]+variance[f]*variance[e]
  cov[:,0,1]=cov[:,1,0]=variance[c];cov[:,0,2]=cov[:,2,0]=-x[:,a]*variance[b];cov[:,1,2]=cov[:,2,1]=x[:,d]*x[:,f]*variance[e]
  solved=np.linalg.solve(cov+1e-16*np.eye(3),r[:,:,None])[:,:,0];result.append(np.maximum(0,np.sum(r*solved,axis=1)))
 return np.stack(result,1)

def main():
 P=ROOT/'output/supported_adaptation_v62_20261129';run=json.loads((P/'sdk-supported-adaptation-v62-B-linux-final/report.json').read_text());m=app.backend('B').load(ROOT/run['rounds'][-1]['checkpoint']);oldrun=json.loads((P/'sdk-tail-guard-v60-B-linux-final/report.json').read_text());old=app.backend('B').load(ROOT/oldrun['rounds'][-1]['checkpoint']);_,v58,b,data=load('B');tr=data['train'];v=data['validation'];ref=sr.reference_without_expert(m,m.meta['input_alignment']);no=copy.deepcopy(m);state=no.meta['input_alignment'].pop('inactive_denoiser');reference=metrics(v['y'],m.predict(v['x']));g=state['risk_guard'];noise=app.rows_data([json.loads(l) for l in (P/'sdk-supported-adaptation-v62-B-linux-final/noise/train.jsonl').read_text().splitlines()],m);fit=energy(m,noise['x'],state['noise_gate']['tau']);total=fit.sum(1);balance=fit.min(1)/np.maximum(total,1e-16)
 configs=[dict(low=l,high=h,balance=b,risk=r,direction=d) for l in (0.,.001,.01,.05,.1) for h in (.95,.99,.999,1.) for b in (0.,.01,.05) for r in ('legacy','down') for d in ('both','up')];records=[[] for _ in configs];stages=[[] for _ in configs];thresholds=[(np.quantile(total,c['low']),np.quantile(total,c['high']),np.quantile(balance,c['balance'])) for c in configs]
 cases=[(s,mag,k,expert.perturb('B',v['x'],tr['x'],m,s,mag,k),v['y'],False) for s,mag,k in specs((621101,627301,627307))]
 folder=P/'sdk-supported-adaptation-v62-B-linux-final'
 for stage in ('clean','shift','noise','other'):
  d=app.rows_data([json.loads(l) for l in (folder/stage/'validation.jsonl').read_text().splitlines()],m);cases.append(('final',0.,stage,d['x'],d['y'],True))
 for i,(seed,mag,kind,x,y,stage) in enumerate(cases):
  short=y<=30;p=no.predict(x);parent=m.predict(x);oldp=old.predict(x);raw=ref._predict_native(x);fixed,keep=dn.transform(m,x,state);keep&=dn.noise_support(m,x,state);inactive=sr.route_indices(m,x)<0;keep&=inactive;denoised=ref._predict_native(fixed);linear,quadratic,_=heads(ref,fixed);prob={'linear':linear,'quadratic':quadratic,'maximum':np.maximum(linear,quadratic)}[g['mode']];protect=(prob>=g['threshold'])&(raw<=g['low'])&dn.noise_support(m,x,state)&inactive;en=energy(m,x,state['noise_gate']['tau']);tot=en.sum(1);bal=en.min(1)/np.maximum(tot,1e-16);baseline=metrics(y,b.predict(x));par=metrics(y,oldp);new=metrics(y,parent);refmetric=metrics(y,raw)
  for cfg,threshold,rows,ss in zip(configs,thresholds,records,stages):
   support=(tot>=threshold[0])&(tot<=threshold[1])&(bal>=threshold[2]);delta=state['amount']*(denoised-p)
   if cfg['direction']=='up':delta=np.maximum(delta,0.)
   q=np.where(keep&support,p+delta,p)
   target=raw+g['fraction']*(q-raw)
   if cfg['risk']=='down':target=np.minimum(q,np.where(raw<=30.,raw,np.maximum(30.,target)))
   q=np.where(protect&support,target,q)
   row=dict(seed=seed,magnitude=mag,kind=kind,active=float(support.mean()),baseline=baseline,reference=reference,v58=refmetric,parent=par,v62=new,candidate=metrics(y,q),shortlife={n:metrics(y[short],z[short]) for n,z in [('v58',raw),('parent',oldp),('v62',parent),('candidate',q)]})
   (ss if stage else rows).append(row)
  if i%24==0:print('CASE',i,flush=True)
 result=[dict(config=c,thresholds=t,summary=summarize(r),cases=r,stages=s) for c,t,r,s in zip(configs,thresholds,records,stages)];(OUT/'B-noise-energy-screen.json').write_text(json.dumps(result,indent=2))
 feasible=[r for r in result if all(s['shortlife']['candidate'][met]<=s['shortlife']['v58'][met]+1e-8 for s in r['stages'] if s['kind']=='noise' for met in ('rmse','mae'))]
 print('FEASIBLE',len(feasible),flush=True)
 for r in sorted(feasible or result,key=lambda r:r['summary']['candidate']['points'],reverse=True)[:20]:print(r['config'],r['summary'],'noise',next(s for s in r['stages'] if s['kind']=='noise')['candidate'],flush=True)
if __name__=='__main__':main()
