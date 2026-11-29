from b_temperature import *
tr=read('clean','train');d=read('clean','validation');y=d['y'];x0=d['x'];records=[];seeds=(670301,670307) if len(sys.argv)<2 else (672301,672307)
def fn(model,x,tau,repair=False):return tempered(model,x,tau,repair,temperature=4.,prior=1.)
cases=[(name,0,0.,read(name,'validation')['x']) for name in ('clean','shift','noise','other')]+[(k,s,a,expert.perturb('B',x0,tr['x'],m,s,a,k)) for s in seeds for a in (.01,.03,.08,.3,.9) for k in ('gain','offset','noise','sparse','student','drop')]
for kind,seed,mag,x in cases:
 p=m.predict(x)
 with patch.object(dn,'posterior',fn):t=m.predict(x)
 for direction in ('both','negative'):
  delta=t-p if direction=='both' else np.minimum(t-p,0)
  for cap in (30.,60.,120.,300.):
   q=np.maximum(p+np.clip(delta,-cap,cap),np.minimum(p,30.));records.append(dict(kind=kind,seed=seed,magnitude=mag,direction=direction,cap=cap,parent=metric(y,p),candidate=metric(y,q)))
 print(kind,seed,mag,flush=True)
summary=[]
for direction in ('both','negative'):
 for cap in (30.,60.,120.,300.):
  rows=[r for r in records if r['direction']==direction and r['cap']==cap];summary.append(dict(direction=direction,cap=cap,parent_mean=float(np.mean([r['parent']['rmse'] for r in rows])),candidate_mean=float(np.mean([r['candidate']['rmse'] for r in rows])),regressions=sum(r['candidate']['rmse']>r['parent']['rmse']+1e-8 for r in rows),parent_worst=max(r['parent']['rmse'] for r in rows),candidate_worst=max(r['candidate']['rmse'] for r in rows),short_max_relative=max(r['candidate']['short_rmse']/r['parent']['short_rmse']-1 for r in rows)))
(O/('B-bounded-temperature'+('-fresh' if len(sys.argv)>1 else '')+'.json')).write_text(json.dumps(dict(summary=summary,cases=records),indent=2));print(summary,flush=True)
