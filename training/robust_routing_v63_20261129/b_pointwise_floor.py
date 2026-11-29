from common import *
import stage_recovery as sr,source_denoising as dn
P=ROOT/'output/supported_adaptation_v62_20261129';run=json.loads((P/'sdk-supported-adaptation-v62-B-linux-final/report.json').read_text());m=app.backend('B').load(ROOT/run['rounds'][-1]['checkpoint']);oldrun=json.loads((P/'sdk-tail-guard-v60-B-linux-final/report.json').read_text());old=app.backend('B').load(ROOT/oldrun['rounds'][-1]['checkpoint']);_,v58,b,data=load('B');tr=data['train'];v=data['validation'];ref=sr.reference_without_expert(m,m.meta['input_alignment']);no=copy.deepcopy(m);state=no.meta['input_alignment'].pop('inactive_denoiser');reference=metrics(v['y'],m.predict(v['x']))
configs=[dict(target=t,count=c,scope=s) for t in ('parent','denoised','blend','v62') for c in (0,4,6) for s in ('inactive','all')];records=[[] for _ in configs];stages=[[] for _ in configs]
cases=[(s,mag,k,expert.perturb('B',v['x'],tr['x'],m,s,mag,k),v['y'],False) for s,mag,k in specs((621101,627301,627307))]
for suffix in ('linux-development6','linux-final'):
 folder=P/f'sdk-supported-adaptation-v62-B-{suffix}'
 for stage in ('clean','shift','noise','other'):
  d=app.rows_data([json.loads(l) for l in (folder/stage/'validation.jsonl').read_text().splitlines()],m);cases.append((suffix,0.,stage,d['x'],d['y'],True))
for seed,mag,kind,x,y,stage in cases:
 short=y<=30;p=no.predict(x);parent=m.predict(x);oldp=old.predict(x);anchor=v58.predict(x);raw=ref._predict_native(x);fixed,keep=dn.transform(m,x,state);inactive=sr.route_indices(m,x)<0;keep &= dn.noise_support(m,x,state)&inactive;denoised=ref._predict_native(fixed);violation=np.sum(abs(expert.physical_relations(x))/np.asarray(m.meta['source_score_expert']['geometry']['physics_threshold'])>1.,axis=1)
 for cfg,rows,ss in zip(configs,records,stages):
  support=violation>=cfg['count'];target={'parent':p,'v62':parent,'denoised':np.where(keep&support,denoised,p),'blend':np.where(keep&support,.5*(denoised+p),p)}[cfg['target']];safe=np.where(anchor<=30.,anchor,np.clip(target,30.,anchor));pred=np.where(inactive,safe,target) if cfg['scope']=='inactive' else safe
  row=dict(seed=seed,magnitude=mag,kind=kind,baseline=metrics(y,b.predict(x)),reference=reference,v58=metrics(y,anchor),parent=metrics(y,oldp),v62=metrics(y,parent),candidate=metrics(y,pred),shortlife={n:metrics(y[short],z[short]) for n,z in [('v58',anchor),('parent',oldp),('v62',parent),('candidate',pred)]});(ss if stage else rows).append(row)
result=[dict(config=c,summary=summarize(r),cases=r,stages=s) for c,r,s in zip(configs,records,stages)];(OUT/'B-pointwise-floor.json').write_text(json.dumps(result,indent=2))
for r in sorted(result,key=lambda r:r['summary']['candidate']['points'],reverse=True)[:12]:print(r['config'],r['summary'],'stages',[(s['seed'],s['kind'],s['candidate'],s['shortlife']['candidate']) for s in r['stages'] if s['kind']=='noise'],flush=True)
