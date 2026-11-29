from common import *
import stage_recovery as sr
from source_baseline_recovery import analyze
P=ROOT/'output/supported_adaptation_v62_20261129';run=json.loads((P/'sdk-supported-adaptation-v62-C-linux-release/report.json').read_text());m=app.backend('C').load(ROOT/run['rounds'][-1]['checkpoint']);_,_,b,data=load('C');tr=data['train'];v=data['validation'];ref=sr.reference_model(m,m.meta['input_alignment']['identity_model']);g=ref.meta['source_support_guard'];vi=g['condition']['sensor_indices'];means=np.asarray(g['condition']['sensor_mean']);scales=np.asarray(g['condition']['sensor_scale']);constant=np.asarray(ref.meta['source_baseline_recovery']['constant_mask']);lab,z,*_=analyze(ref,tr['x']);models={}
def features(z):
 z=np.clip(z,-8,8);return np.c_[z,z*z,np.ones(len(z))]
for ridge in (10.,100.,1000.):
 weights=np.zeros((6,43,21));thresholds={q:np.ones((6,21))*1e6 for q in (.975,.995,.9999)}
 for k in range(6):
  a=features(z[lab==k]);yy=z[lab==k];indices=np.flatnonzero(~constant[k])
  for j in indices:
   use=np.ones(43,bool);use[[j,21+j]]=False;aa=a[:,use];w=np.linalg.solve(aa.T@aa+ridge*np.eye(41),aa.T@yy[:,j]);weights[k,use,j]=w
  residual=yy-a@weights[k]
  for q in thresholds:thresholds[q][k]=np.maximum(np.quantile(abs(residual),q,axis=0),.01)
 models[ridge]=(weights,thresholds);np.savez(OUT/f'C-polynomial-repair-{ridge}.npz',weights=weights,**{str(q):a for q,a in thresholds.items()})
ids=np.arange(len(v['y']));x=v['x'][ids];y=v['y'][ids];short=y<=30;reference=metrics(y,m.predict(x));configs=[dict(ridge=r,quantile=q,ratio=ratio,positive=positive,negative=negative) for r in (100.,1000.) for q in (.975,.995) for ratio in (1.,1.25,1.5) for positive in (.25,.5,.75,1.) for negative in (.25,.5,.75,1.)];records=[[] for _ in configs]
for i,(seed,mag,kind) in enumerate([(0,0.,'clean'),(627307,.01,'sparse'),(623301,.3,'offset'),(623301,.9,'offset')]):
 q=expert.perturb('C',x,tr['x'],m,seed,mag,kind);p=m.predict(q);raw=b.predict(q);lab,z,dist,outside,strong=analyze(ref,q);eligible=~strong&(sr.route_indices(m,q)<0);f=features(z);cache={}
 for ridge,(w,thrs) in models.items():
  estimate=np.einsum('ni,nij->nj',f,w[lab]);residual=z-estimate
  for quantile,thr in thrs.items():
   norm=np.where(constant[lab],0.,abs(residual)/thr[lab]);order=np.sort(norm,axis=1);ratio=order[:,-1]/np.maximum(order[:,-2],1e-8);col=norm.argmax(1);active=eligible&(order[:,-1]>1.);ix=np.flatnonzero(active);u=z.copy();u[ix,col[ix]]=estimate[ix,col[ix]];fixed=q.copy();fixed[:,vi]=u*scales[lab]+means[lab];target=p.copy()
   if len(ix):target[ix]=ref.predict(fixed[ix])
   cache[(ridge,quantile)]=(target,ratio)
 for cfg,rows in zip(configs,records):
  target,ratio=cache[(cfg['ridge'],cfg['quantile'])];pred=p+np.where(target>p,cfg['positive'],cfg['negative'])*(ratio>=cfg['ratio'])*(target-p);rows.append(dict(seed=seed,magnitude=mag,kind=kind,baseline=metrics(y,raw),reference=reference,v58=metrics(y,raw),parent=metrics(y,p),candidate=metrics(y,pred),shortlife={n:metrics(y[short],z[short]) for n,z in [('v58',raw),('parent',p),('candidate',pred)]}))
 if i%24==0:print('CASE',i,flush=True)
result=[dict(config=c,summary=summarize(r),cases=r) for c,r in zip(configs,records)];(OUT/'C-polynomial-direction-screen.json').write_text(json.dumps(result,indent=2))
feasible=[r for r in result if r['cases'][0]['candidate']['rmse']<=r['cases'][0]['parent']['rmse']+1e-8 and r['summary']['candidate']['mean_rmse']<=r['summary']['parent']['mean_rmse']];print('FEASIBLE',len(feasible),flush=True)
for r in sorted(feasible or result,key=lambda r:r['summary']['candidate']['points'],reverse=True)[:12]:print(r['config'],r['summary'],'clean',r['cases'][0]['parent'],r['cases'][0]['candidate'],flush=True)
