from common import *
import stage_recovery as sr
from source_baseline_recovery import analyze
P=ROOT/'output/supported_adaptation_v62_20261129';run=json.loads((P/'sdk-supported-adaptation-v62-C-linux-release/report.json').read_text());m=app.backend('C').load(ROOT/run['rounds'][-1]['checkpoint']);_,v58,b,data=load('C');tr=data['train'];v=data['validation'];ref=sr.reference_model(m,m.meta['input_alignment']['identity_model']);g=ref.meta['source_support_guard'];vi=g['condition']['sensor_indices'];lab=analyze(ref,tr['x'])[0];directions={}
for name,target in [('label',tr['y']),('teacher',ref.predict(tr['x']))]:
 directions[name]=np.stack([np.mean((tr['x'][lab==k][:,vi]-tr['x'][lab==k][:,vi].mean(0))*(target[lab==k]-target[lab==k].mean())[:,None],axis=0)/np.var(target[lab==k]) for k in range(6)])
np.savez(OUT/'C-sensitivity-directions.npz',**directions)
ids=np.random.default_rng(630001).choice(len(v['y']),4096,replace=False);x=v['x'][ids];y=v['y'][ids];short=y<=30;reference=metrics(y,m.predict(x));configs=[dict(direction=d,step=s,ratio=r,low=lo,amount=a) for d in directions for s in (10.,30.) for r in (.25,.5,.75,1.) for lo in (.1,.25,.5) for a in (.5,1.)];records=[[] for _ in configs];diagnostics=[]
for i,(seed,mag,kind) in enumerate(specs((621101,623301,627301,627307))):
 q=expert.perturb('C',x,tr['x'],m,seed,mag,kind);p=m.predict(q);raw=b.predict(q);labels,_,_,_,strong=analyze(ref,q);eligible=strong&(sr.route_indices(m,q)<0);slopes={}
 for name,direction in directions.items():
  for step in (10.,30.):
   qp=q.copy();qm=q.copy();qp[:,vi]+=step*direction[labels];qm[:,vi]-=step*direction[labels];a=(ref.predict(qp)-ref.predict(qm))/(2*step);b0=(b.predict(qp)-b.predict(qm))/(2*step);slopes[(name,step)]=(a,b0)
 for cfg,rows in zip(configs,records):
  a,b0=slopes[(cfg['direction'],cfg['step'])];use=eligible&(b0>=cfg['low'])&(b0<=2.)&(a<cfg['ratio']*b0);pr=p+cfg['amount']*use*(raw-p);rows.append(dict(seed=seed,magnitude=mag,kind=kind,active=float(use.mean()),baseline=metrics(y,raw),reference=reference,v58=metrics(y,raw),parent=metrics(y,p),candidate=metrics(y,pr),shortlife={n:metrics(y[short],z[short]) for n,z in [('v58',raw),('parent',p),('candidate',pr)]}))
 if seed==623301 and kind=='offset':diagnostics.append(dict(seed=seed,mag=mag,kind=kind,slopes={str(k):[np.quantile(z,[.1,.5,.9]).tolist() for z in pair] for k,pair in slopes.items()}))
 if i%24==0:print('CASE',i,flush=True)
result=[dict(config=c,summary=summarize(r),cases=r) for c,r in zip(configs,records)];(OUT/'C-sensitivity-screen.json').write_text(json.dumps(dict(diagnosis=diagnostics,results=result),indent=2))
for r in sorted(result,key=lambda r:r['summary']['candidate']['points'],reverse=True)[:20]:print(r['config'],r['summary'],flush=True)
