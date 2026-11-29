from common import *
import stage_recovery as sr
from source_baseline_recovery import analyze
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
P=ROOT/'output/supported_adaptation_v62_20261129';run=json.loads((P/'sdk-supported-adaptation-v62-C-linux-release/report.json').read_text());m=app.backend('C').load(ROOT/run['rounds'][-1]['checkpoint']);_,v58,b,data=load('C');tr=data['train'];v=data['validation'];ref=sr.reference_model(m,m.meta['input_alignment']['identity_model']);g=ref.meta['source_support_guard'];vi=g['condition']['sensor_indices'];means=np.asarray(g['condition']['sensor_mean']);scales=np.asarray(g['condition']['sensor_scale']);precision=np.asarray(g['precision']);diag=np.diagonal(precision,axis1=1,axis2=2);constant=np.asarray(ref.meta['source_baseline_recovery']['constant_mask']);labels,z,*_=analyze(ref,tr['x']);threshold=np.stack([np.maximum(np.quantile(abs(z[labels==k]@precision[k])/np.sqrt(diag[k]),.95,axis=0),.1) for k in range(6)])
def proposal(q):
 lab,z,d,outside,strong=analyze(ref,q);residual=np.einsum('ni,nij->nj',z,precision[lab]);norm=abs(residual)/np.sqrt(diag[lab])/threshold[lab];norm=np.where(constant[lab],0.,norm);order=np.sort(norm,axis=1);ratio=order[:,-1]/np.maximum(order[:,-2],1e-8);col=norm.argmax(1);active=(~strong)&(norm[np.arange(len(z)),col]>1.);ix=np.flatnonzero(active);u=z.copy();u[ix,col[ix]]-=residual[ix,col[ix]]/diag[lab[ix],col[ix]];fixed=q.copy();fixed[:,vi]=u*scales[lab]+means[lab];p=ref.predict(q);target=p.copy()
 if len(ix):target[ix]=ref.predict(fixed[ix])
 raw=b.predict(q);feat=np.c_[np.sign(z)*np.log1p(abs(z)),np.sign(residual)*np.log1p(abs(residual)/np.sqrt(diag[lab])),np.eye(21)[col],p,raw,target-p,ratio,d/np.asarray(g['bounds'])[lab],np.eye(6)[lab]]
 return feat,active,p,target
cache=OUT/'C-learned-repair-data.npz'
if cache.exists():
 with np.load(cache) as z:f=z['f'];target=z['target'];weight=z['weight']
else:
 rng=np.random.default_rng(630501);fx=[];targets=[];weights=[];scale=tr['x'].std(0)
 for i in range(72):
  ids=rng.choice(len(tr['y']),2048,replace=False);x=tr['x'][ids];q=x.copy();mag=np.exp(rng.uniform(np.log(.0003),np.log(.08),(len(x),1)));lab=analyze(ref,x)[0]
  if i%6:
   count=1 if i%3 else 3
   for k in range(count):
    choices=np.argmax(rng.random((len(x),21))*~constant[lab],axis=1);cols=np.asarray(vi)[choices];q[np.arange(len(x)),cols]+=rng.uniform(-1,1,len(x))*mag[:,0]*scale[cols]
  f0,active,p,pr=proposal(q);clean=ref.predict(x);delta=pr-p;keep=active&(abs(delta)>1e-6);t=np.clip((clean[keep]-p[keep])/delta[keep],0.,1.);w=np.minimum(delta[keep]**2,10000.)*(8. if i%6==0 else 1.)
  fx.append(f0[keep].astype('float32'));targets.append(t);weights.append(w)
  if i%12==0:print('SOURCE',i,flush=True)
 ids=rng.choice(len(tr['y']),32768,replace=False);x=tr['x'][ids];f0,active,p,pr=proposal(x);keep=active&(abs(pr-p)>1e-6);fx.append(f0[keep].astype('float32'));targets.append(np.zeros(keep.sum()));weights.append(np.minimum((pr[keep]-p[keep])**2,10000.)*8.);f=np.concatenate(fx);target=np.concatenate(targets);weight=np.concatenate(weights);weight/=weight.mean();np.savez(cache,f=f,target=target,weight=weight)
print('TRAIN',f.shape,flush=True)
ids=np.random.default_rng(630001).choice(len(v['y']),4096,replace=False);x=v['x'][ids];y=v['y'][ids];short=y<=30;reference=metrics(y,m.predict(x));cached=[]
for seed,mag,kind in specs((621101,623301,627301,627307)):
 q=expert.perturb('C',x,tr['x'],m,seed,mag,kind);f0,active,p,pr=proposal(q);actual=m.predict(q);raw=b.predict(q);active&=sr.route_indices(m,q)<0;cached.append((seed,mag,kind,f0,active,actual,pr-p,raw))
results=[]
for trees in (24,48,96):
 with threadpool_limits(limits=1):est=HistGradientBoostingRegressor(max_iter=trees,max_leaf_nodes=7,max_bins=63,min_samples_leaf=128,l2_regularization=100.,learning_rate=.1,early_stopping=False,random_state=630501).fit(f,target,sample_weight=weight)
 forest,values=expert.trees.export(est);(OUT/f'C-repair-selector-{trees}.json').write_text(json.dumps(forest));np.savez(OUT/f'C-repair-selector-{trees}.npz',values=values);probs=[np.clip(est.predict(c[3]),0.,1.) for c in cached]
 for cut in (0.,.25,.5,.75):
  for hard in (False,True):
   rows=[]
   for (seed,mag,kind,ff,active,p,delta,raw),prob in zip(cached,probs):
    w=(prob>=cut).astype(float) if hard else prob*(prob>=cut);pr=np.maximum(0,p+w*active*delta);rows.append(dict(seed=seed,magnitude=mag,kind=kind,baseline=metrics(y,raw),reference=reference,v58=metrics(y,raw),parent=metrics(y,p),candidate=metrics(y,pr),shortlife={n:metrics(y[short],z[short]) for n,z in [('v58',raw),('parent',p),('candidate',pr)]}))
   results.append(dict(config=dict(trees=trees,cut=cut,hard=hard),summary=summarize(rows),cases=rows))
 print('FIT',trees,flush=True)
(OUT/'C-learned-repair-screen.json').write_text(json.dumps(results,indent=2))
for r in sorted(results,key=lambda r:r['summary']['candidate']['points'],reverse=True)[:15]:print(r['config'],r['summary'],'clean',r['cases'][0]['candidate'],flush=True)
