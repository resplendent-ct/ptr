from b_temperature import *
choice=min((r for r in json.loads((O/'B-temperature-screen.json').read_text())['choices'] if r['allowed']),key=lambda r:r['metrics']['rmse']);tr=read('clean','train');va=read('clean','validation');y=va['y'];x0=va['x'];records=[];seeds=(670301,670307) if len(sys.argv)<2 else (671301,671307)
def fn(model,x,tau,repair=False):return tempered(model,x,tau,repair,temperature=choice['temperature'],prior=choice['prior'])
for kind,seed,mag in [('clean',0,0.)]+[(k,s,a) for s in seeds for a in (.01,.03,.08,.3,.9) for k in ('gain','offset','noise','sparse','student','drop')]:
 x=expert.perturb('B',x0,tr['x'],m,seed,mag,kind);p=m.predict(x)
 with patch.object(dn,'posterior',fn):q=m.predict(x)
 records.append(dict(kind=kind,seed=seed,magnitude=mag,parent=metric(y,p),candidate=metric(y,q)));print(kind,seed,mag,records[-1]['parent']['rmse'],records[-1]['candidate']['rmse'],flush=True)
summary=dict(parent_mean=float(np.mean([r['parent']['rmse'] for r in records])),candidate_mean=float(np.mean([r['candidate']['rmse'] for r in records])),regressions=sum(r['candidate']['rmse']>r['parent']['rmse']+1e-8 for r in records),parent_worst=max(r['parent']['rmse'] for r in records),candidate_worst=max(r['candidate']['rmse'] for r in records),short_max_relative=max(r['candidate']['short_rmse']/r['parent']['short_rmse']-1 for r in records))
(O/('B-temperature-broad'+('-fresh' if len(sys.argv)>1 else '')+'.json')).write_text(json.dumps(dict(choice=choice,summary=summary,cases=records),indent=2));print(summary,flush=True)
