from common import *
import stage_recovery as sr,source_denoising as dn
from source_life_risk import heads
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

def features(m,x,tau):
 scale=np.asarray(m.meta['source_denoising']['scale']);tau=np.asarray(tau);tau=tau.reshape(-1) if tau.ndim else tau;parts=[]
 for off in (0,17):
  for i,j,k in ((3,11,9),(5,8,9),(12,8,11)):
   i+=off;j+=off;k+=off;r=x[:,i]*x[:,j]-x[:,k];variance=tau*tau*((scale[i]*x[:,j])**2+(scale[j]*x[:,i])**2+scale[k]**2)+tau**4*scale[i]**2*scale[j]**2;parts.append(r/np.sqrt(np.maximum(variance,1e-20)))
 p=np.stack(parts,1);z=(x-np.asarray(m.meta['source_denoising']['mean']))/scale;relations=expert.physical_relations(x)/np.maximum(np.asarray(tau).reshape(-1,1),1e-8)
 return np.c_[np.sign(p)*np.log1p(abs(p)),np.log1p(abs(p)),np.sign(relations)*np.log1p(abs(relations)),np.clip(z,-10,10)]

def main():
 P=ROOT/'output/supported_adaptation_v62_20261129';run=json.loads((P/'sdk-supported-adaptation-v62-B-linux-final/report.json').read_text());m=app.backend('B').load(ROOT/run['rounds'][-1]['checkpoint']);oldrun=json.loads((P/'sdk-tail-guard-v60-B-linux-final/report.json').read_text());old=app.backend('B').load(ROOT/oldrun['rounds'][-1]['checkpoint']);_,v58,b,data=load('B');tr=data['train'];v=data['validation'];ref=sr.reference_without_expert(m,m.meta['input_alignment']);no=copy.deepcopy(m);state=no.meta['input_alignment'].pop('inactive_denoiser');reference=metrics(v['y'],m.predict(v['x']));g=state['risk_guard'];rng=np.random.default_rng(630121);fx=[];fy=[];scale=tr['x'].std(0)
 for i in range(72):
  ix=rng.choice(len(tr['x']),2048,replace=False);x=tr['x'][ix];tau=np.exp(rng.uniform(np.log(.003),np.log(.15),(len(ix),1)));kind=('noise','gain','noise','offset','noise','sparse','noise','student','noise','drop','noise','clean')[i%12];q=x.copy();mag=tau*np.exp(rng.uniform(-2.,2.,(len(ix),1)))
  if kind=='noise':q+=rng.normal(size=q.shape)*scale*tau
  elif kind=='student':q+=rng.standard_t(3,size=q.shape)/np.sqrt(3)*scale*mag
  elif kind=='gain':q*=np.exp(rng.uniform(-1,1,q.shape if i%2 else (1,q.shape[1]))*mag)
  elif kind in ('offset','sparse'):
   d=rng.uniform(-1,1,q.shape if i%2 else (1,q.shape[1]))*mag*scale
   if kind=='sparse':d*=rng.random(q.shape)<.2
   q+=d
  elif kind=='drop':
   rows=np.arange(len(q));cols=rng.integers(q.shape[1],size=len(q));q[rows,cols]=tr['x'].mean(0)[cols]
  fx.append(features(m,q,tau));fy.append(np.full(len(q),kind=='noise'))
 fx=np.concatenate(fx);fy=np.concatenate(fy);estimators={}
 for trees,leaves in ((16,7),(24,5),(48,3)):
  with threadpool_limits(limits=1):est=HistGradientBoostingClassifier(max_iter=trees,max_leaf_nodes=leaves,max_bins=63,min_samples_leaf=128,l2_regularization=20,learning_rate=.15,early_stopping=False,random_state=630121).fit(fx,fy)
  estimators[(trees,leaves)]=est;forest,values=expert.trees.export(est);np.savez(OUT/f'B-noise-detector-{trees}-{leaves}.npz',values=values);(OUT/f'B-noise-detector-{trees}-{leaves}.json').write_text(json.dumps(forest));print('FIT',trees,leaves,len(values),flush=True)
 configs=[dict(trees=t,leaves=l,threshold=v,risk=r,direction=d,count=c) for t,l in estimators for v in (.1,.25,.5,.75,.9) for r in ('legacy','down') for d in ('both','up') for c in (0,4,6)];records=[[] for _ in configs];stages=[[] for _ in configs];cases=[(s,mag,k,expert.perturb('B',v['x'],tr['x'],m,s,mag,k),v['y'],False) for s,mag,k in specs((621101,627301,627307))]
 folder=P/'sdk-supported-adaptation-v62-B-linux-final'
 for stage in ('clean','shift','noise','other'):
  d=app.rows_data([json.loads(l) for l in (folder/stage/'validation.jsonl').read_text().splitlines()],m);cases.append(('final',0.,stage,d['x'],d['y'],True))
 for i,(seed,mag,kind,x,y,stage) in enumerate(cases):
  short=y<=30;p=no.predict(x);parent=m.predict(x);oldp=old.predict(x);raw=ref._predict_native(x);fixed,keep=dn.transform(m,x,state);keep&=dn.noise_support(m,x,state);inactive=sr.route_indices(m,x)<0;keep&=inactive;denoised=ref._predict_native(fixed);linear,quadratic,_=heads(ref,fixed);prob={'linear':linear,'quadratic':quadratic,'maximum':np.maximum(linear,quadratic)}[g['mode']];protect=(prob>=g['threshold'])&(raw<=g['low'])&dn.noise_support(m,x,state)&inactive;f=features(m,x,state['noise_gate']['tau']);scores={k:e.predict_proba(f)[:,1] for k,e in estimators.items()};baseline=metrics(y,b.predict(x));par=metrics(y,oldp);new=metrics(y,parent);refmetric=metrics(y,raw);violation=np.sum(abs(expert.physical_relations(x))/np.asarray(m.meta['source_score_expert']['geometry']['physics_threshold'])>1.,axis=1)
  for cfg,rows,ss in zip(configs,records,stages):
   support=(scores[(cfg['trees'],cfg['leaves'])]>=cfg['threshold'])&(violation>=cfg['count']);delta=state['amount']*(denoised-p)
   if cfg['direction']=='up':delta=np.maximum(delta,0.)
   q=np.where(keep&support,p+delta,p);target=raw+g['fraction']*(q-raw)
   if cfg['risk']=='down':target=np.minimum(q,np.where(raw<=30.,raw,np.maximum(30.,target)))
   q=np.where(protect&support,target,q);row=dict(seed=seed,magnitude=mag,kind=kind,active=float(support.mean()),baseline=baseline,reference=reference,v58=refmetric,parent=par,v62=new,candidate=metrics(y,q),shortlife={n:metrics(y[short],z[short]) for n,z in [('v58',raw),('parent',oldp),('v62',parent),('candidate',q)]});(ss if stage else rows).append(row)
  if i%24==0:print('CASE',i,flush=True)
 result=[dict(config=c,summary=summarize(r),cases=r,stages=s) for c,r,s in zip(configs,records,stages)];(OUT/'B-noise-classifier-screen.json').write_text(json.dumps(result,indent=2));feasible=[r for r in result if all(s['shortlife']['candidate'][met]<=s['shortlife']['v58'][met]+1e-8 for s in r['stages'] if s['kind']=='noise' for met in ('rmse','mae'))];print('FEASIBLE',len(feasible),flush=True)
 for r in sorted(feasible or result,key=lambda r:r['summary']['candidate']['points'],reverse=True)[:20]:print(r['config'],r['summary'],'noise',next(s for s in r['stages'] if s['kind']=='noise')['candidate'],flush=True)
if __name__=='__main__':main()
