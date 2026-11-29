from common import *
import stage_recovery as sr,source_denoising as dn
P=ROOT/'output/supported_adaptation_v62_20261129';run=json.loads((P/'sdk-supported-adaptation-v62-B-linux-final/report.json').read_text());m=app.backend('B').load(ROOT/run['rounds'][-1]['checkpoint']);oldrun=json.loads((P/'sdk-tail-guard-v60-B-linux-final/report.json').read_text());old=app.backend('B').load(ROOT/oldrun['rounds'][-1]['checkpoint']);_,v58,b,data=load('B');tr=data['train'];v=data['validation'];ref=sr.reference_without_expert(m,m.meta['input_alignment']);no=copy.deepcopy(m);state=no.meta['input_alignment'].pop('inactive_denoiser');reference=metrics(v['y'],m.predict(v['x']));directions={}
for name,target in [('label',tr['y']),('teacher',no.predict(tr['x']))]:directions[name]=np.mean((tr['x']-tr['x'].mean(0))*(target-target.mean())[:,None],axis=0)/np.var(target)
configs=[dict(direction=d,step=s,ratio=r,low=lo,amount=a) for d in directions for s in (10.,30.,100.) for r in (.25,.5,.75,1.) for lo in (.01,.1,.25) for a in (.5,1.)];records=[[] for _ in configs];stage_records=[[] for _ in configs];cases=[(s,mag,k,expert.perturb('B',v['x'],tr['x'],m,s,mag,k),v['y'],False) for s,mag,k in specs((621101,627301,627307))]
for stage in ('clean','shift','noise','other'):
 d=app.rows_data([json.loads(l) for l in (P/'sdk-supported-adaptation-v62-B-linux-final'/stage/'validation.jsonl').read_text().splitlines()],m);cases.append(('final',0.,stage,d['x'],d['y'],True))
for i,(seed,mag,kind,x,y,stage) in enumerate(cases):
 short=y<=30;p=no.predict(x);parent=m.predict(x);oldp=old.predict(x);raw=ref._predict_native(x);baseline=metrics(y,b.predict(x));par=metrics(y,oldp);new=metrics(y,parent);refmetric=metrics(y,raw);inactive=sr.route_indices(m,x)<0;slopes={}
 for name,direction in directions.items():
  for step in (10.,30.,100.):
   qp=x+step*direction;qm=x-step*direction;slopes[(name,step)]=((m.predict(qp)-m.predict(qm))/(2*step),(no.predict(qp)-no.predict(qm))/(2*step))
 for cfg,rows,stages in zip(configs,records,stage_records):
  sn,so=slopes[(cfg['direction'],cfg['step'])];use=inactive&(so>=cfg['low'])&(so<=2.)&(sn<cfg['ratio']*so);q=parent+cfg['amount']*use*(p-parent);row=dict(seed=seed,magnitude=mag,kind=kind,baseline=baseline,reference=reference,v58=refmetric,parent=par,v62=new,candidate=metrics(y,q),shortlife={n:metrics(y[short],z[short]) for n,z in [('v58',raw),('parent',oldp),('v62',parent),('candidate',q)]});(stages if stage else rows).append(row)
 if i%24==0:print('CASE',i,flush=True)
result=[dict(config=c,summary=summarize(r),cases=r,stages=s) for c,r,s in zip(configs,records,stage_records)];(OUT/'B-sensitivity-screen.json').write_text(json.dumps(result,indent=2));feasible=[r for r in result if all(s['shortlife']['candidate'][met]<=s['shortlife']['v58'][met]+1e-8 for s in r['stages'] if s['kind']=='noise' for met in ('rmse','mae'))];print('FEASIBLE',len(feasible),flush=True)
for r in sorted(feasible or result,key=lambda r:r['summary']['candidate']['points'],reverse=True)[:20]:print(r['config'],r['summary'],'noise',next(s for s in r['stages'] if s['kind']=='noise')['candidate'],flush=True)
