from common import *
import stage_recovery as sr
from source_baseline_recovery import analyze
from source_support_guard import reference as original
P=ROOT/'output/supported_adaptation_v62_20261129';run=json.loads((P/'sdk-supported-adaptation-v62-C-linux-release/report.json').read_text());m=app.backend('C').load(ROOT/run['rounds'][-1]['checkpoint']);_,v58,b,data=load('C');tr=data['train'];v=data['validation']
ids=np.random.default_rng(630001).choice(len(v['y']),4096,replace=False);x=v['x'][ids];y=v['y'][ids];short=y<=30;ref=sr.reference_model(m,m.meta['input_alignment']['identity_model']);reference=metrics(y,m.predict(x));limits=np.asarray(ref.meta['source_support_guard']['bounds']);maximum=np.asarray(ref.meta['source_baseline_recovery']['max_distance'])
configs=[dict(mode=mode,threshold=t,amount=a) for mode in ('ratio','maxratio','outside','soft') for t in (.25,.5,1.,2.,4.) for a in (.25,.5,.75,1.)];records=[[] for _ in configs];diag=[]
for seed,mag,kind in specs((621101,623301,627301,627307)):
 q=expert.perturb('C',x,tr['x'],m,seed,mag,kind);p=m.predict(q);raw=original(ref,q,bounded=False);base=b.predict(q);labels,z,distance,outside,strong=analyze(ref,q);routes=sr.route_indices(m,q);eligible=(~strong)&(routes<0)
 for cfg,rows in zip(configs,records):
  value=distance/(maximum[labels] if cfg['mode']=='maxratio' else limits[labels]);use=eligible&(value>=cfg['threshold']);w=cfg['amount']*use
  if cfg['mode']=='outside':w=cfg['amount']*eligible*outside
  elif cfg['mode']=='soft':w=cfg['amount']*eligible*np.clip(value/cfg['threshold']-1.,0.,1.)
  pr=p+w*(raw-p);rows.append(dict(seed=seed,magnitude=mag,kind=kind,baseline=metrics(y,base),reference=reference,v58=metrics(y,base),parent=metrics(y,p),candidate=metrics(y,pr),shortlife={n:metrics(y[short],z[short]) for n,z in [('v58',base),('parent',p),('candidate',pr)]}))
 if (mag==.01 and kind=='sparse') or kind=='clean':
  import source_robust_native as native
  diag.append(dict(seed=seed,mag=mag,kind=kind,current=metrics(y,p),original=metrics(y,raw),native=metrics(y,native.forecast(ref,q)),outside=float(outside.mean()),strong=float(strong.mean()),distance_quantiles=np.quantile(distance/limits[labels],[0,.1,.5,.9,1]).tolist()))
result=[dict(config=c,summary=summarize(r),cases=r) for c,r in zip(configs,records)];(OUT/'C-transition-screen.json').write_text(json.dumps(dict(diagnosis=diag,results=result),indent=2))
print(json.dumps(diag),flush=True)
for r in sorted(result,key=lambda r:r['summary']['candidate']['points'],reverse=True)[:15]:print(r['config'],r['summary'],flush=True)
