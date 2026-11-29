from common import *
import stage_recovery as sr,source_denoising as dn
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import lsqr
from b_noise_energy_screen import energy
P=ROOT/'output/supported_adaptation_v62_20261129';run=json.loads((P/'sdk-supported-adaptation-v62-B-linux-final/report.json').read_text());m=app.backend('B').load(ROOT/run['rounds'][-1]['checkpoint']);oldrun=json.loads((P/'sdk-tail-guard-v60-B-linux-final/report.json').read_text());old=app.backend('B').load(ROOT/oldrun['rounds'][-1]['checkpoint']);_,v58,b,data=load('B');tr=data['train'];v=data['validation'];ref=sr.reference_without_expert(m,m.meta['input_alignment']);no=copy.deepcopy(m);state=no.meta['input_alignment'].pop('inactive_denoiser');reference=metrics(v['y'],m.predict(v['x']));noise=app.rows_data([json.loads(l) for l in (P/'sdk-supported-adaptation-v62-B-linux-final/noise/train.jsonl').read_text().splitlines()],m);forest=m.meta['source_score_expert']['forest'];nodes=forest['nodes'];leaf_ids=[i for i,row in enumerate(nodes) if row[1]<0];mapping={v:i for i,v in enumerate(leaf_ids)}
def design(x):
 raw=ref._predict_native(x);f,_=expert.features('B',ref,x,raw,ref.meta['source_score_expert']['geometry']);columns=[]
 for root in forest['roots']:
  ids=np.full(len(x),root,dtype=int)
  while True:
   active=np.array([nodes[i][1]>=0 for i in ids]);ix=np.flatnonzero(active)
   if not len(ix):break
   for node in np.unique(ids[ix]):
    use=np.flatnonzero(ids==node);feature,left,right,threshold=nodes[node];ids[use]=np.where(f[use,feature]<=threshold,left,right)
  columns.append(np.array([mapping[i] for i in ids]))
 c=np.stack(columns,axis=1);r=np.repeat(np.arange(len(x)),len(columns));return csr_matrix((np.ones(c.size),(r,c.ravel())),shape=(len(x),len(leaf_ids))),raw
A,_=design(noise['x']);p=no.predict(noise['x']);target=noise['y']-p;coefficients={}
for short_weight in (1.,5.,20.,100.):
 w=np.sqrt(np.where(noise['y']<=30.,short_weight,1.))
 for ridge in (100.,1000.,10000.):
  fit=lsqr(A.multiply(w[:,None]),target*w,damp=np.sqrt(ridge),iter_lim=150,atol=1e-7,btol=1e-7);coefficients[(short_weight,ridge)]=fit[0];print('FIT',short_weight,ridge,fit[2],flush=True)
en=energy(m,noise['x'],state['noise_gate']['tau']).sum(1);bounds={q:(float(np.quantile(en,q)),float(np.quantile(en,.999))) for q in (0.,.01,.05)}
configs=[dict(short_weight=w,ridge=r,amount=a,count=c,energy=e) for w,r in coefficients for a in (.25,.5,1.) for c in (0,4,6) for e in (None,0.,.01,.05)];records=[[] for _ in configs];stage_records=[[] for _ in configs];cases=[(s,mag,k,expert.perturb('B',v['x'],tr['x'],m,s,mag,k),v['y'],False) for s,mag,k in specs((621101,627301,627307))]
for stage in ('clean','shift','noise','other'):
 d=app.rows_data([json.loads(l) for l in (P/'sdk-supported-adaptation-v62-B-linux-final'/stage/'validation.jsonl').read_text().splitlines()],m);cases.append(('final',0.,stage,d['x'],d['y'],True))
for i,(seed,mag,kind,x,y,stage) in enumerate(cases):
 short=y<=30;A,raw=design(x);p=no.predict(x);parent=m.predict(x);oldp=old.predict(x);support=dn.noise_support(m,x,state)&(sr.route_indices(m,x)<0);violation=np.sum(abs(expert.physical_relations(x))/np.asarray(m.meta['source_score_expert']['geometry']['physics_threshold'])>1.,axis=1);ens=energy(m,x,state['noise_gate']['tau']).sum(1);deltas={k:A@value for k,value in coefficients.items()};baseline=metrics(y,b.predict(x));par=metrics(y,oldp);new=metrics(y,parent);refmetric=metrics(y,raw)
 for cfg,rows,stages in zip(configs,records,stage_records):
  use=support&(violation>=cfg['count'])
  if cfg['energy'] is not None:lo,hi=bounds[cfg['energy']];use&=(ens>=lo)&(ens<=hi)
  q=np.maximum(0,p+cfg['amount']*use*deltas[(cfg['short_weight'],cfg['ridge'])]);row=dict(seed=seed,magnitude=mag,kind=kind,baseline=baseline,reference=reference,v58=refmetric,parent=par,v62=new,candidate=metrics(y,q),shortlife={n:metrics(y[short],z[short]) for n,z in [('v58',raw),('parent',oldp),('v62',parent),('candidate',q)]});(stages if stage else rows).append(row)
 if i%24==0:print('CASE',i,flush=True)
result=[dict(config=c,summary=summarize(r),cases=r,stages=s) for c,r,s in zip(configs,records,stage_records)];(OUT/'B-shared-leaf-screen.json').write_text(json.dumps(result,indent=2));np.savez(OUT/'B-shared-leaf-weights.npz',**{f'{k[0]}-{k[1]}':v for k,v in coefficients.items()});feasible=[r for r in result if all(s['shortlife']['candidate'][met]<=s['shortlife']['v58'][met]+1e-8 for s in r['stages'] if s['kind']=='noise' for met in ('rmse','mae')) and next(s for s in r['stages'] if s['kind']=='noise')['candidate']['rmse']<458.2709];print('FEASIBLE',len(feasible),flush=True)
for r in sorted(feasible or result,key=lambda r:r['summary']['candidate']['points'],reverse=True)[:20]:print(r['config'],r['summary'],'noise',next(s for s in r['stages'] if s['kind']=='noise')['candidate'],flush=True)
