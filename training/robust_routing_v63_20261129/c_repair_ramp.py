from common import *
import stage_recovery as sr
from source_baseline_recovery import analyze
P=ROOT/'output/supported_adaptation_v62_20261129';run=json.loads((P/'sdk-supported-adaptation-v62-C-linux-release/report.json').read_text());m=app.backend('C').load(ROOT/run['rounds'][-1]['checkpoint']);_,v58,b,data=load('C');tr=data['train'];v=data['validation'];ids=np.arange(len(v['y']));x=v['x'][ids];y=v['y'][ids];short=y<=30;ref=sr.reference_model(m,m.meta['input_alignment']['identity_model']);reference=metrics(y,m.predict(x))
g=ref.meta['source_support_guard'];vi=g['condition']['sensor_indices'];means=np.asarray(g['condition']['sensor_mean']);scales=np.asarray(g['condition']['sensor_scale']);precision=np.asarray(g['precision']);diag=np.diagonal(precision,axis1=1,axis2=2);constant=np.asarray(ref.meta['source_baseline_recovery']['constant_mask']);labels,z,*_=analyze(ref,tr['x']);thresholds={}
for quantile in (.95,.975,.995):thresholds[quantile]=np.stack([np.maximum(np.quantile(abs(z[labels==k]@precision[k])/np.sqrt(diag[k]),quantile,axis=0),.1) for k in range(6)])
configs=[dict(quantile=t,upper=u,amount=a) for t in thresholds for u in (1.25,1.5,2.,3.,5.,10.) for a in (.5,1.,1.5)];records=[[] for _ in configs]
for index,(seed,mag,kind) in enumerate([(0,0.,'clean'),(627307,.01,'sparse')]):
 q=expert.perturb('C',x,tr['x'],m,seed,mag,kind);p=m.predict(q);raw=b.predict(q);lab,z,d,outside,strong=analyze(ref,q);eligible=(~strong)&(sr.route_indices(m,q)<0);cache={}
 residual=np.einsum('ni,nij->nj',z,precision[lab]);distance=d/np.asarray(g['bounds'])[lab]
 for quantile,threshold in thresholds.items():
  norm=abs(residual)/np.sqrt(diag[lab])/threshold[lab];norm=np.where(constant[lab],0.,norm);order=np.sort(norm,axis=1);ratio=order[:,-1]/np.maximum(order[:,-2],1e-8);col=norm.argmax(1);active=eligible&(norm[np.arange(len(z)),col]>1.);ix=np.flatnonzero(active);u=z.copy();u[ix,col[ix]]-=residual[ix,col[ix]]/diag[lab[ix],col[ix]];fixed=q.copy();fixed[:,vi]=u*scales[lab]+means[lab];pred=p.copy()
  if len(ix):pred[ix]=ref.predict(fixed[ix])
  cache[quantile]=(pred,order[:,-1],active)
 for cfg,rows in zip(configs,records):
  target,score,active=cache[cfg['quantile']];use=active;pr=p+cfg['amount']*np.clip((score-1)/(cfg['upper']-1),0,1)*use*(target-p)
  rows.append(dict(seed=seed,magnitude=mag,kind=kind,active=float(use.mean()),baseline=metrics(y,raw),reference=reference,v58=metrics(y,raw),parent=metrics(y,p),candidate=metrics(y,pr),shortlife={n:metrics(y[short],z[short]) for n,z in [('v58',raw),('parent',p),('candidate',pr)]}))
 if index%24==0:print('CASE',index+1,flush=True)
result=[dict(config=c,summary=summarize(r),cases=r) for c,r in zip(configs,records)];(OUT/'C-repair-ramp-screen.json').write_text(json.dumps(result,indent=2))
feasible=[r for r in result if r['cases'][0]['candidate']['rmse']<=r['cases'][0]['parent']['rmse']+1e-9];print('FEASIBLE',len(feasible),flush=True)
for r in sorted(feasible or result,key=lambda r:r['cases'][1]['candidate']['rmse'])[:12]:print(r['config'],r['summary'],'clean',r['cases'][0]['candidate'],flush=True)
