from common import *
import stage_recovery as sr,source_denoising as dn
from source_life_risk import heads
P=ROOT/'output/supported_adaptation_v62_20261129';run=json.loads((P/'sdk-supported-adaptation-v62-B-linux-final/report.json').read_text());m=app.backend('B').load(ROOT/run['rounds'][-1]['checkpoint']);oldrun=json.loads((P/'sdk-tail-guard-v60-B-linux-final/report.json').read_text());old=app.backend('B').load(ROOT/oldrun['rounds'][-1]['checkpoint']);_,v58,b,data=load('B');tr=data['train'];v=data['validation'];ref=sr.reference_without_expert(m,m.meta['input_alignment']);no=copy.deepcopy(m);state=no.meta['input_alignment'].pop('inactive_denoiser');reference=metrics(v['y'],m.predict(v['x']));g=state['risk_guard']
configs=[dict(risk=r,direction=d,count=n,threshold=t,low=lo) for r in ('linear','quadratic','maximum','minimum') for d in ('both',) for n in (0,4,6) for t in (.1,.5,.9,.99) for lo in (240.,1000.)];records=[[] for _ in configs];stages=[[] for _ in configs]
cases=[(s,mag,k,expert.perturb('B',v['x'],tr['x'],m,s,mag,k),v['y'],False) for s,mag,k in specs((621101,627301,627307))]
for suffix in ('linux-development6','linux-final'):
 folder=P/f'sdk-supported-adaptation-v62-B-{suffix}'
 for stage in ('clean','shift','noise','other'):
  d=app.rows_data([json.loads(l) for l in (folder/stage/'validation.jsonl').read_text().splitlines()],m);cases.append((suffix,0.,stage,d['x'],d['y'],True))
for seed,mag,kind,x,y,stage in cases:
 short=y<=30;p=no.predict(x);parent=m.predict(x);oldp=old.predict(x);raw=ref._predict_native(x);fixed,keep=dn.transform(m,x,state);keep&=dn.noise_support(m,x,state);inactive=sr.route_indices(m,x)<0;keep&=inactive;denoised=ref._predict_native(fixed);linear,quadratic,_=heads(ref,x);prob={'linear':linear,'quadratic':quadratic,'maximum':np.maximum(linear,quadratic)}[g['mode']];protect=(prob>=g['threshold'])&(raw<=g['low'])&dn.noise_support(m,x,state)&inactive
 violation=np.sum(abs(expert.physical_relations(x))/np.asarray(m.meta['source_score_expert']['geometry']['physics_threshold'])>1.,axis=1)
 for cfg,rows,ss in zip(configs,records,stages):
  delta=state['amount']*(denoised-p)
  if cfg['direction']=='down':delta=np.minimum(delta,0.)
  elif cfg['direction']=='up':delta=np.maximum(delta,0.)
  support=violation>=cfg['count'];q=np.where(keep&support,p+delta,p)
  prob={'linear':linear,'quadratic':quadratic,'maximum':np.maximum(linear,quadratic),'minimum':np.minimum(linear,quadratic)}[cfg['risk']]
  protect=(prob>=cfg['threshold'])&(raw<=cfg['low'])&dn.noise_support(m,x,state)&inactive
  q=np.where(protect&support,raw,q)
  q=np.where(parent<=30.,parent,np.clip(q,30.,parent))
  row=dict(seed=seed,magnitude=mag,kind=kind,baseline=metrics(y,b.predict(x)),reference=reference,v58=metrics(y,raw),parent=metrics(y,oldp),v62=metrics(y,parent),candidate=metrics(y,q),shortlife={n:metrics(y[short],z[short]) for n,z in [('v58',raw),('parent',oldp),('v62',parent),('candidate',q)]})
  (ss if stage else rows).append(row)
result=[dict(config=c,summary=summarize(r),cases=r,stages=s) for c,r,s in zip(configs,records,stages)];(OUT/'B-bounded-risk-screen.json').write_text(json.dumps(result,indent=2))
feasible=[r for r in result if all(s['shortlife']['candidate'][met]<=s['shortlife']['v58'][met]+1e-8 for s in r['stages'] if s['kind']=='noise' and s['seed']=='linux-final' for met in ('rmse','mae')) and next(s for s in r['stages'] if s['kind']=='noise' and s['seed']=='linux-final')['candidate']['rmse']<458.27]
print('FEASIBLE',len(feasible),flush=True)
for r in sorted(feasible or result,key=lambda r:r['summary']['candidate']['points'],reverse=True)[:20]:print(r['config'],r['summary'],'stages',[(s['seed'],s['kind'],s['candidate'],s['shortlife']['candidate']) for s in r['stages'] if s['kind']=='noise'],flush=True)
