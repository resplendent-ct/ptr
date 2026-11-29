from common import *
import stage_recovery as sr
from source_baseline_recovery import analyze
P=ROOT/'output/supported_adaptation_v62_20261129';run=json.loads((P/'sdk-supported-adaptation-v62-C-linux-release/report.json').read_text());m=app.backend('C').load(ROOT/run['rounds'][-1]['checkpoint']);_,v58,b,data=load('C');tr=data['train'];v=data['validation'];ids=np.random.default_rng(630001).choice(len(v['y']),4096,replace=False);x=v['x'][ids];y=v['y'][ids];short=y<=30;ref=sr.reference_model(m,m.meta['input_alignment']['identity_model']);reference=metrics(y,m.predict(x))
configs=[dict(low=lo,high=hi,down=d,up=u) for lo in (0.,30.,60.) for hi in (150.,240.,350.) for d in (5.,15.,30.,60.) for u in (5.,15.,30.,60.)];records=[[] for _ in configs]
for index,(seed,mag,kind) in enumerate(specs((621101,623301,627301,627307))):
 q=expert.perturb('C',x,tr['x'],m,seed,mag,kind);p=m.predict(q);raw=b.predict(q);*_,strong=analyze(ref,q);eligible=strong&(sr.route_indices(m,q)<0)
 for cfg,rows in zip(configs,records):
  use=eligible&(raw>=cfg['low'])&(raw<=cfg['high']);pr=np.where(use,np.clip(p,np.maximum(0.,raw-cfg['down']),raw+cfg['up']),p)
  rows.append(dict(seed=seed,magnitude=mag,kind=kind,baseline=metrics(y,raw),reference=reference,v58=metrics(y,raw),parent=metrics(y,p),candidate=metrics(y,pr),shortlife={n:metrics(y[short],z[short]) for n,z in [('v58',raw),('parent',p),('candidate',pr)]}))
 if index%24==0:print('CASE',index+1,flush=True)
result=[dict(config=c,summary=summarize(r),cases=r) for c,r in zip(configs,records)];(OUT/'C-midrange-guard-screen.json').write_text(json.dumps(result,indent=2))
for r in sorted(result,key=lambda r:r['summary']['candidate']['points'],reverse=True)[:15]:print(r['config'],r['summary'],flush=True)
for r in sorted(result,key=lambda r:r['summary']['candidate']['mean_rmse'])[:5]:print('RMSE',r['config'],r['summary'],flush=True)
