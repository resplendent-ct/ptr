from b_temperature import *

def physical_tempered(model,x,tau,repair=False):
 old=original(model,x,tau,repair)
 if not repair:return old
 new=tempered(model,x,tau,True,temperature=4.,prior=1.)
 scale=np.asarray(model.meta['source_score_expert']['geometry']['physics_threshold']);a=np.max(abs(expert.physical_relations(old[0]))/scale,1);b=np.max(abs(expert.physical_relations(new[0]))/scale,1)
 return np.where((b<a)[:,None],new[0],old[0]),old[1],old[2]

if __name__=='__main__':
 tr=read('clean','train');va=read('clean','validation');y=va['y'];x0=va['x'];records=[];seeds=(670301,670307) if len(sys.argv)<2 else (675301,675307)
 cases=[(name,0,0.,read(name,'validation')['x']) for name in ('clean','shift','noise','other')]+[(k,s,a,expert.perturb('B',x0,tr['x'],m,s,a,k)) for s in seeds for a in (.01,.03,.08,.3,.9) for k in ('gain','offset','noise','sparse','student','drop')]
 for kind,seed,mag,x in cases:
  p=m.predict(x)
  with patch.object(dn,'posterior',physical_tempered):q=m.predict(x)
  records.append(dict(kind=kind,seed=seed,magnitude=mag,parent=metric(y,p),candidate=metric(y,q)));print(kind,seed,mag,records[-1]['parent']['rmse'],records[-1]['candidate']['rmse'],flush=True)
 summary=dict(parent_mean=float(np.mean([r['parent']['rmse'] for r in records])),candidate_mean=float(np.mean([r['candidate']['rmse'] for r in records])),regressions=sum(r['candidate']['rmse']>r['parent']['rmse']+1e-8 for r in records),parent_worst=max(r['parent']['rmse'] for r in records),candidate_worst=max(r['candidate']['rmse'] for r in records),short_max_relative=max(r['candidate']['short_rmse']/r['parent']['short_rmse']-1 for r in records))
 (O/('B-physical-temperature'+('-fresh' if len(sys.argv)>1 else '')+'.json')).write_text(json.dumps(dict(summary=summary,cases=records),indent=2));print(summary,flush=True)
