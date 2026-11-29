from common import *
import stage_recovery as sr
from source_baseline_recovery import analyze
P=ROOT/'output/supported_adaptation_v62_20261129';run=json.loads((P/'sdk-supported-adaptation-v62-C-linux-release/report.json').read_text());m=app.backend('C').load(ROOT/run['rounds'][-1]['checkpoint']);_,v58,b,data=load('C');tr=data['train'];v=data['validation'];ids=np.random.default_rng(630001).choice(len(v['y']),4096,replace=False);x=v['x'][ids];y=v['y'][ids];short=y<=30;ref=sr.reference_model(m,m.meta['input_alignment']['identity_model']);reference=metrics(y,m.predict(x))
g=ref.meta['source_support_guard'];vi=g['condition']['sensor_indices'];means=np.asarray(g['condition']['sensor_mean']);scales=np.asarray(g['condition']['sensor_scale']);precision=np.asarray(g['precision']);diag=np.diagonal(precision,axis1=1,axis2=2);constant=np.asarray(ref.meta['source_baseline_recovery']['constant_mask']);labels,z,*_=analyze(ref,tr['x']);thresholds={}
for quantile in (.95,.975,.99):
 thresholds[quantile]=np.stack([np.maximum(np.quantile(abs(z[labels==k]@precision[k])/np.sqrt(diag[k]),quantile,axis=0),.1) for k in range(6)])
configs=[dict(quantile=t,steps=1,mode='hard',floor=f,limit=lo) for t in (.95,.975,.99) for f in ('min','shrink','all_min') for lo in (0.,30.,60.,100.,150.)];records=[[] for _ in configs];start=time.monotonic()
for index,(seed,mag,kind) in enumerate(specs((621101,623301,627301,627307))):
 q=expert.perturb('C',x,tr['x'],m,seed,mag,kind);p=m.predict(q);raw=b.predict(q);lab,z,d,outside,strong=analyze(ref,q);eligible=(~strong)&(sr.route_indices(m,q)<0)
 for cfg,rows in zip(configs,records):
  u=z.copy();threshold=thresholds[cfg['quantile']][lab];seen=np.zeros_like(u,bool)
  for step in range(cfg['steps']):
   residual=np.einsum('ni,nij->nj',u,precision[lab]);standard=abs(residual)/np.sqrt(diag[lab])/threshold;standard=np.where(constant[lab]|seen,0.,standard);col=standard.argmax(1);use=eligible&(standard[np.arange(len(z)),col]>1.);ix=np.flatnonzero(use)
   if not len(ix):break
   e=residual[ix,col[ix]]/diag[lab[ix],col[ix]];lim=threshold[ix,col[ix]]/np.sqrt(diag[lab[ix],col[ix]])
   u[ix,col[ix]]-=e if cfg['mode']=='hard' else e-np.clip(e,-lim,lim);seen[ix,col[ix]]=True
  active=np.any(seen,axis=1);fixed=q.copy();fixed[:,vi]=u*scales[lab]+means[lab];pred=p.copy()
  if np.any(active):pred[active]=ref.predict(fixed[active])
  
  inactive=sr.route_indices(m,q)<0;use=inactive&strong if cfg['floor']!='all_min' else inactive;target=np.where(raw<=cfg['limit'],raw,np.clip(pred,cfg['limit'],raw)) if cfg['floor']=='shrink' else np.where(raw>=cfg['limit'],np.minimum(pred,raw),pred);pred=np.where(use,target,pred)
  rows.append(dict(seed=seed,magnitude=mag,kind=kind,active=float(active.mean()),baseline=metrics(y,raw),reference=reference,v58=metrics(y,raw),parent=metrics(y,p),candidate=metrics(y,pred),shortlife={n:metrics(y[short],z[short]) for n,z in [('v58',raw),('parent',p),('candidate',pred)]}))
 if index%12==0:print('CASE',index+1,'seconds',time.monotonic()-start,flush=True)
result=[dict(config=c,summary=summarize(r),cases=r) for c,r in zip(configs,records)];(OUT/'C-directional-repair-screen.json').write_text(json.dumps(result,indent=2))
for r in sorted(result,key=lambda r:r['summary']['candidate']['points'],reverse=True)[:12]:print(r['config'],r['summary'],flush=True)
