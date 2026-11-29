"""Bounded serialized pointwise calibration memory after frozen v67.
A causal adapter update/replay with reused condition geometry and current-TRAIN fitted support, not a full backbone/SDK retraining run.
Current TRAIN/current development only; allow at most 0.5% auxiliary MAE and short-life degradation but require primary RMSE decrease. This margin is an exploratory choice, not an official rule. Historical
labels are evaluation-only and are never used to tune/select a new entry.
"""
from common import *
key=sys.argv[1];assert key=='C';m,read,folder=load(key);source=read('clean','train');va=read('clean','validation');dev,hold=group_folds(va,key)[:2]
if key=='B':hold=group_folds(va,key)[-1];dev=np.setdiff1d(np.arange(len(va['y'])),hold)
ref=sr.reference_without_expert(m,m.meta['input_alignment'])if key=='B'else sr.reference_model(m,m.meta['input_alignment']['identity_model']);geom=m.meta['input_alignment']['reference'];mu=np.asarray(geom['mean']);scale=np.asarray(geom['scale']);precision=np.asarray(m.meta['input_alignment']['precision']);parent_count=expert.parameter_footprint(m,m.meta['input_alignment']);rng=np.random.default_rng(690317);gs=np.unique(source['group']);chosen=rng.choice(gs,max(2,int(.7*len(gs))),replace=False);train=slice_data(source,np.flatnonzero(np.isin(source['group'],chosen)));source_yq=np.quantile(source['y'],(.1,.25,.5,.75,.9))
def distance(x):
 from source_support_guard import analyze
 lab,_,d,_=analyze(m,x);return np.maximum(d/np.asarray(m.meta['source_support_guard']['bounds'])[lab],0)
source_limit=float(np.quantile(distance(source['x']),.999));base_geometry=[]
def base_distance(x,policy):
 d=distance(x)
 if policy=='legacy_aware':
  for entry in [m.meta['input_alignment']]+m.meta['input_alignment'].get('memories',[]):d=np.minimum(d,distance(sr.apply_entry(x,entry)))
 return d

def score_entries(x,memory,policy):
 best=base_distance(x,policy);routes=np.full(len(x),-1,int)
 for j,e in enumerate(memory):
  fixed=restored(x,e);d=distance(fixed);use=(d<best*e['ratio'])&(d<=e['limit']);routes[use]=j;best=np.where(use,d,best)
 return routes

def predict(x,memory,policy):
 p=m.predict(x);route=score_entries(x,memory,policy)
 for j,e in enumerate(memory):
  use=route==j
  if np.any(use):target=ref.predict(restored(x[use],e));p[use]+=e['alpha']*(target-p[use])
 return np.maximum(p,0.)

def stored(memory):return [{k:v.tolist()if isinstance(v,np.ndarray)else v for k,v in e.items()}for e in memory]
def loaded(payload):return [dict(e,gain=np.asarray(e['gain']),offset=np.asarray(e['offset']))for e in payload]
# Recurrent input stages; no stage identity is ever supplied to predict().
specs=[('clean',None,0.,0),('gain-a','gain',.08,692301),('noise','noise',.03,692307),('offset','offset',.08,692311),('gain-a-return','gain',.08,692301),('sparse','sparse',.3,692317),('gain-b','gain',.01,692321),('clean-return',None,0.,0),('offset-return','offset',.08,692311)]
specs=[('clean',None,0.,0),('offset-new','offset',.3,693101),('gain-new','gain',.3,693107),('noise-new','noise',.08,693109),('sparse-new','sparse',.08,693113),('gain-new-return','gain',.3,693107),('clean-return',None,0.,0),('offset-new-return','offset',.3,693101)]
data=[]
for name,kind,mag,seed in specs:
 tx=train['x']if kind is None else expert.perturb(key,train['x'],source['x'],m,seed+11 if kind in ('noise','student')else seed,mag,kind);vx=va['x']if kind is None else expert.perturb(key,va['x'],source['x'],m,seed,mag,kind);data.append(dict(name=name,train=tx,dev=vx[dev],hold=vx[hold]))
reports={}
for policy in ('raw_only',):
 memory=[];seen=[];rounds=[];ydev=va['y'][dev];yhold=va['y'][hold]
 for index,ds in enumerate(data):
  tick=time.monotonic();cpu_started=time.process_time();p=predict(ds['dev'],memory,policy);before=metric(ydev,p);alignment=fit_affine(source['x'],ds['train'],key,m);target_shift=float(np.max(abs(np.quantile(train['y'],(.1,.25,.5,.75,.9))-source_yq))/max(source_yq[-1]-source_yq[0],1.));best=None
  if target_shift<=.05:
   for ratio in (.2,.5,.8):
    for alpha in (.1,.25,.5,.75,1.):
     entry=dict(alignment,ratio=ratio,alpha=alpha,limit=max(source_limit,float(np.quantile(distance(restored(ds['train'],alignment)),.999))));candidate=(memory+[entry])[-3:];q=predict(ds['dev'],candidate,policy);value=metric(ydev,q);allowed=all(value[k]<=before[k]*1.005+1e-9 for k in ('mae','short_rmse','short_mae'))and value['rmse']<before['rmse']-.001
     if allowed and(best is None or value['rmse']<best[0]):best=(value['rmse'],candidate,entry)
  fit_cpu_seconds=time.process_time()-cpu_started;fit_wall_seconds=time.monotonic()-tick
  if best:memory=best[1]
  payload=stored(memory);(O/f'{key}-fresh-stream-{policy}-{index+1}.json').write_text(json.dumps(payload));memory=loaded(json.loads(json.dumps(payload)))
  params=parent_count+expert.geometry_count(payload,set());assert params<=99936
  pred=predict(ds['hold'],memory,policy);base=m.predict(ds['hold']);after=metric(yhold,pred);historical=[]
  for old,anchor in seen:
   value=metric(yhold,predict(old['hold'],memory,policy));historical.append(dict(name=old['name'],anchor=anchor,current=value,rmse_delta=value['rmse']-anchor['rmse'],short_delta=value['short_rmse']-anchor['short_rmse']))
  # Pointwise independence and serialized state equivalence on held-out inputs.
  if best:
   ix=np.linspace(0,len(ds['hold'])-1,32,dtype=int);xx=ds['hold'][ix];batch=predict(xx,memory,policy);single=np.array([predict(x[None],memory,policy)[0]for x in xx]);np.testing.assert_allclose(batch,single,rtol=1e-9,atol=1e-7)
  round=dict(fit_cpu_seconds=fit_cpu_seconds,fit_wall_seconds=fit_wall_seconds,index=index+1,name=ds['name'],accepted=bool(best),selected=None if not best else {k:v for k,v in best[2].items()if k not in ('gain','offset')},parent=metric(yhold,base),candidate=after,effective_parameters=params,memories=len(memory),target_shift=target_shift,historical=historical,update_seconds=time.monotonic()-tick);rounds.append(round);seen.append((ds,after));print(key,policy,index+1,ds['name'],bool(best),round['parent']['rmse'],after['rmse'],'historymax',max([h['rmse_delta']for h in historical]or[0.]),flush=True)
 reports[policy]=dict(summary=aggregate(rounds),accepted_updates=sum(r['accepted']for r in rounds),historical_max_rmse_regression=max([h['rmse_delta']for r in rounds for h in r['historical']]or[0.]),historical_max_short_regression=max([h['short_delta']for r in rounds for h in r['historical']]or[0.]),rounds=rounds)
 (O/f'{key}-sequential-fresh.json').write_text(json.dumps(dict(scope=__doc__,development_rows=len(dev),confirmation_rows=len(hold),max_new_calibration_memories=3,protocols=reports),indent=2))
print('COMPLETE',key,{k:{a:b for a,b in v.items()if a!='rounds'}for k,v in reports.items()},flush=True)
