from common import *
import stage_recovery as sr,source_denoising as dn
from source_life_risk import heads
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
P=ROOT/'output/supported_adaptation_v62_20261129';run=json.loads((P/'sdk-supported-adaptation-v62-B-linux-final/report.json').read_text());m=app.backend('B').load(ROOT/run['rounds'][-1]['checkpoint']);oldrun=json.loads((P/'sdk-tail-guard-v60-B-linux-final/report.json').read_text());old=app.backend('B').load(ROOT/oldrun['rounds'][-1]['checkpoint']);_,v58,b,data=load('B');tr=data['train'];v=data['validation'];ref=sr.reference_without_expert(m,m.meta['input_alignment']);no=copy.deepcopy(m);state=no.meta['input_alignment'].pop('inactive_denoiser');reference=metrics(v['y'],m.predict(v['x']));noise=app.rows_data([json.loads(l) for l in (P/'sdk-supported-adaptation-v62-B-linux-final/noise/train.jsonl').read_text().splitlines()],m)
def features(x):
 s=m.meta['source_denoising'];z=(x-np.asarray(s['mean']))/np.asarray(s['scale']);cent=np.asarray(s['centers']);var=np.asarray(s['variance'])+state['tau']**2;delta=z[:,None,:]-cent[None];logp=-.5*(np.sum(delta**2/var[None],axis=2)+np.log(var).sum(1))+np.log(np.asarray(s['weights']));logp-=logp.max(1,keepdims=True);w=np.exp(logp);w/=w.sum(1,keepdims=True);fixed,_=dn.transform(m,x,state);raw=ref._predict_native(x);den=ref._predict_native(fixed);p=no.predict(x);linear,quad,_=heads(ref,fixed)
 return np.c_[w,raw/1000.,den/1000.,p/1000.,linear,quad,np.sum(-w*np.log(np.maximum(w,1e-16)),axis=1)],raw,den,p
f,*_=features(noise['x']);y=noise['y']<=30;scaler=StandardScaler().fit(f);estimators={}
for c in (.001,.01,.1,1.,10.):
 with threadpool_limits(limits=1):est=LogisticRegression(C=c,max_iter=1000).fit(scaler.transform(f),y)
 estimators[f'logistic{c}']=(est,True)
for t,l in ((16,7),(24,5),(48,3)):
 with threadpool_limits(limits=1):est=HistGradientBoostingClassifier(max_iter=t,max_leaf_nodes=l,max_bins=63,min_samples_leaf=30,l2_regularization=10,learning_rate=.15,early_stopping=False,random_state=630331).fit(f,y)
 estimators[f'tree{t}x{l}']=(est,False)
configs=[dict(model=name,threshold=t,direction=d,count=n,low=lo) for name in estimators for t in (.01,.03,.1,.25,.5,.75,.9) for d in ('both','up') for n in (0,4,6) for lo in (240.,1000.)];records=[[] for _ in configs];stage_records=[[] for _ in configs]
cases=[(s,mag,k,expert.perturb('B',v['x'],tr['x'],m,s,mag,k),v['y'],False) for s,mag,k in specs((621101,627301,627307))]
for stage in ('clean','shift','noise','other'):
 d=app.rows_data([json.loads(l) for l in (P/'sdk-supported-adaptation-v62-B-linux-final'/stage/'validation.jsonl').read_text().splitlines()],m);cases.append(('final',0.,stage,d['x'],d['y'],True))
for i,(seed,mag,kind,x,y,stage) in enumerate(cases):
 short=y<=30;f,raw,den,p=features(x);scores={name:est.predict_proba(scaler.transform(f) if linear else f)[:,1] for name,(est,linear) in estimators.items()};_,keep=dn.transform(m,x,state);support=dn.noise_support(m,x,state)&(sr.route_indices(m,x)<0);keep&=support;parent=m.predict(x);oldp=old.predict(x);baseline=metrics(y,b.predict(x));par=metrics(y,oldp);new=metrics(y,parent);refmetric=metrics(y,raw);violation=np.sum(abs(expert.physical_relations(x))/np.asarray(m.meta['source_score_expert']['geometry']['physics_threshold'])>1.,axis=1)
 for cfg,rows,stages in zip(configs,records,stage_records):
  supported=support&(violation>=cfg['count']);delta=state['amount']*(den-p)
  if cfg['direction']=='up':delta=np.maximum(delta,0.)
  q=np.where(keep&supported,p+delta,p);protect=(scores[cfg['model']]>=cfg['threshold'])&(raw<=cfg['low'])&supported;q=np.where(protect,raw,q)
  row=dict(seed=seed,magnitude=mag,kind=kind,baseline=baseline,reference=reference,v58=refmetric,parent=par,v62=new,candidate=metrics(y,q),shortlife={n:metrics(y[short],z[short]) for n,z in [('v58',raw),('parent',oldp),('v62',parent),('candidate',q)]});(stages if stage else rows).append(row)
 if i%24==0:print('CASE',i,flush=True)
result=[dict(config=c,summary=summarize(r),cases=r,stages=s) for c,r,s in zip(configs,records,stage_records)];(OUT/'B-posterior-risk-screen.json').write_text(json.dumps(result,indent=2));feasible=[r for r in result if all(s['shortlife']['candidate'][met]<=s['shortlife']['v58'][met]+1e-8 for s in r['stages'] if s['kind']=='noise' for met in ('rmse','mae'))];print('FEASIBLE',len(feasible),flush=True)
for r in sorted(feasible or result,key=lambda r:r['summary']['candidate']['points'],reverse=True)[:20]:print(r['config'],r['summary'],'noise',next(s for s in r['stages'] if s['kind']=='noise')['candidate'],flush=True)
