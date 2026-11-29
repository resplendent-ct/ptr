from common import *
import stage_recovery as sr
from source_baseline_recovery import analyze
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
P=ROOT/'output/supported_adaptation_v62_20261129';run=json.loads((P/'sdk-supported-adaptation-v62-C-linux-release/report.json').read_text());m=app.backend('C').load(ROOT/run['rounds'][-1]['checkpoint']);_,v58,b,data=load('C');tr=data['train'];v=data['validation'];ref=sr.reference_model(m,m.meta['input_alignment']['identity_model']);rng=np.random.default_rng(630401)
def features(x,p,raw):return np.c_[expert.features('C',ref,x,p,None)[0],raw,p-raw,np.minimum(p,raw)]
path=OUT/'C-source-residual-data.npz'
if path.exists():
 with np.load(path) as z:f=z['f'];target=z['target'];teacher=z['teacher'];weight=z['weight']
else:
 fx=[];targets=[];teachers=[];weights=[]
 for seed in (630403,630409,630419,630421,630431,630439):
  ix=rng.choice(len(tr['y']),2048,replace=False);x=tr['x'][ix];y=tr['y'][ix];clean=ref.predict(x);clean_rmse=metrics(y,clean)['rmse']
  for mag in (.005,.025,.1,.5):
   for kind in ('gain','offset','noise','sparse','student','drop'):
    q=expert.perturb('C',x,tr['x'],ref,seed,mag,kind);p=ref.predict(q);raw=b.predict(q);fx.append(features(q,p,raw).astype('float32'));targets.append(y-p);teachers.append(clean-p);weights.append(np.full(len(p),1/max(10.,metrics(y,raw)['rmse']-clean_rmse)))
  print('SOURCE',seed,flush=True)
 ix=rng.choice(len(tr['y']),32768,replace=False);x=tr['x'][ix];y=tr['y'][ix];p=ref.predict(x);raw=b.predict(x);fx.append(features(x,p,raw).astype('float32'));targets.append(y-p);teachers.append(np.zeros(len(y)));weights.append(np.full(len(y),.2));f=np.concatenate(fx);target=np.concatenate(targets);teacher=np.concatenate(teachers);weight=np.concatenate(weights);weight/=weight.mean();np.savez(path,f=f,target=target,teacher=teacher,weight=weight);del fx,targets,teachers,weights
print('TRAIN',f.shape,flush=True)
ids=np.random.default_rng(630001).choice(len(v['y']),4096,replace=False);x=v['x'][ids];y=v['y'][ids];short=y<=30;reference=metrics(y,m.predict(x));cached=[]
for seed,mag,kind in specs((621101,623301,627301,627307)):
 q=expert.perturb('C',x,tr['x'],m,seed,mag,kind);p=m.predict(q);raw=b.predict(q);ff=features(q,p,raw).astype('float32');strong=analyze(ref,q)[-1];inactive=sr.route_indices(m,q)<0;cached.append((seed,mag,kind,p,raw,ff,strong,inactive))
result=[]
for mix,ridge in ((0.,200.),(.5,200.),(0.,2000.)):
 with threadpool_limits(limits=1):est=HistGradientBoostingRegressor(max_iter=144,max_leaf_nodes=15,max_bins=63,min_samples_leaf=256,l2_regularization=ridge,learning_rate=.08,early_stopping=False,random_state=630401).fit(f,(1-mix)*target+mix*teacher,sample_weight=weight)
 forest,values=expert.trees.export(est);tag=f'{mix}-{ridge}';(OUT/f'C-source-residual-{tag}.json').write_text(json.dumps(forest));np.savez(OUT/f'C-source-residual-{tag}.npz',values=values);deltas=[est.predict(c[5]) for c in cached]
 for amount in (.1,.25,.5,1.):
  for gate in ('all','strong','non_strong'):
   rows=[]
   for (seed,mag,kind,p,raw,ff,strong,inactive),delta in zip(cached,deltas):
    use=inactive&(strong if gate=='strong' else ~strong if gate=='non_strong' else True);pred=np.maximum(0,p+amount*use*delta);rows.append(dict(seed=seed,magnitude=mag,kind=kind,baseline=metrics(y,raw),reference=reference,v58=metrics(y,raw),parent=metrics(y,p),candidate=metrics(y,pred),shortlife={n:metrics(y[short],z[short]) for n,z in [('v58',raw),('parent',p),('candidate',pred)]}))
   result.append(dict(config=dict(mix=mix,ridge=ridge,amount=amount,gate=gate),summary=summarize(rows),cases=rows))
 print('FIT',tag,'best',sorted(result,key=lambda r:r['summary']['candidate']['points'],reverse=True)[0]['config'],flush=True)
(OUT/'C-source-residual-screen.json').write_text(json.dumps(result,indent=2))
for r in sorted(result,key=lambda r:r['summary']['candidate']['points'],reverse=True)[:15]:print(r['config'],r['summary'],'clean',r['cases'][0]['candidate'],flush=True)
