from common import *
import stage_recovery as sr
from source_baseline_recovery import analyze
P=ROOT/'output/supported_adaptation_v62_20261129';run=json.loads((P/'sdk-supported-adaptation-v62-C-linux-release/report.json').read_text());m=app.backend('C').load(ROOT/run['rounds'][-1]['checkpoint']);_,v58,b,data=load('C');tr=data['train'];v=data['validation'];ref=sr.reference_model(m,m.meta['input_alignment']['identity_model']);g=ref.meta['source_support_guard'];vi=g['condition']['sensor_indices'];mu=np.asarray(g['condition']['sensor_mean']);scale=np.asarray(g['condition']['sensor_scale']);pr=np.asarray(g['precision']);diag=np.diagonal(pr,axis1=1,axis2=2);constant=np.asarray(ref.meta['source_baseline_recovery']['constant_mask']);lab,z,*_=analyze(ref,tr['x']);threshold=np.stack([np.maximum(np.quantile(abs(z[lab==k]@pr[k])/np.sqrt(diag[k]),.975,axis=0),.1) for k in range(6)]);ids=np.random.default_rng(630001).choice(len(v['y']),4096,replace=False);x=v['x'][ids];y=v['y'][ids];short=y<=30;reference=metrics(y,m.predict(x));configs=[dict(iterations=n,limit=l,amount=a) for n in (1,3,7,15) for l in (.5,1.,2.,4.) for a in (.25,.5,1.)];records=[[] for _ in configs]
for i,(seed,mag,kind) in enumerate(specs((621101,623301,627301,627307))):
 q=expert.perturb('C',x,tr['x'],m,seed,mag,kind);p=m.predict(q);raw=b.predict(q);lab,z,d,outside,strong=analyze(ref,q);inactive=sr.route_indices(m,q)<0;cached={}
 for limit in (.5,1.,2.,4.):
  u=z.copy();u=np.where(constant[lab],0.,u);u=np.clip(u,-1e4,1e4)
  for step in range(1,16):
   residual=np.einsum('ni,nij->nj',u,pr[lab]);ratio=abs(residual)/np.sqrt(diag[lab])/threshold[lab];ratio=np.where(constant[lab],0.,ratio);col=ratio.argmax(1);ix=np.flatnonzero(inactive&(ratio[np.arange(len(q)),col]>limit));u[ix,col[ix]]-=residual[ix,col[ix]]/diag[lab[ix],col[ix]]
   if step in (1,3,7,15):
    fixed=q.copy();fixed[:,vi]=u*scale[lab]+mu[lab];target=p.copy();target[inactive]=ref.predict(fixed[inactive]);cached[(step,limit)]=target
 for cfg,rows in zip(configs,records):
  pred=p+cfg['amount']*(cached[(cfg['iterations'],cfg['limit'])]-p);rows.append(dict(seed=seed,magnitude=mag,kind=kind,baseline=metrics(y,raw),reference=reference,v58=metrics(y,raw),parent=metrics(y,p),candidate=metrics(y,pred),shortlife={n:metrics(y[short],z[short]) for n,z in [('v58',raw),('parent',p),('candidate',pred)]}))
 if i%24==0:print('CASE',i,flush=True)
result=[dict(config=c,summary=summarize(r),cases=r) for c,r in zip(configs,records)];(OUT/'C-sparse-manifold.json').write_text(json.dumps(result,indent=2))
for r in sorted(result,key=lambda r:r['summary']['candidate']['points'],reverse=True)[:12]:print(r['config'],r['summary'],flush=True)
