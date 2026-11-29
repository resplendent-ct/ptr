from b_temperature import *
from source_life_risk import heads

def combine(model,x,p,*,raw=None):
 state=dn.state_of(model)
 if state is None or state['amount']==0:return p
 support=dn.noise_support(model,x,state)
 if not np.any(support):return p
 old_fixed,keep=dn.transform(model,x,state);fixed=tempered(model,x,state['tau'],True,temperature=4.,prior=1.)[0]
 ref=sr.reference_without_expert(model,model.meta['input_alignment'])
 if raw is None:raw=ref._predict_native(x)
 denoised=ref._predict_native(fixed);keep &= support;blend=(1-state['amount'])*p+state['amount']*denoised
 if 'risk_guard' in state:
  linear,quadratic,_=heads(ref,fixed);old_linear,old_quadratic,_=heads(ref,old_fixed);q=np.where(keep,blend,p);g=state['risk_guard']
  prob={'linear':linear,'quadratic':quadratic,'maximum':np.maximum(linear,quadratic)}[g['mode']];old_prob={'linear':old_linear,'quadratic':old_quadratic,'maximum':np.maximum(old_linear,old_quadratic)}[g['mode']]
  protect=((prob>=g['threshold'])|(old_prob>=g['threshold']))&(raw<=g['low'])&support
  return np.where(protect,raw+g['fraction']*(q-raw),q)
 return np.where(keep,sr.apply_short_guard(blend,raw,state['guard']),p)

if __name__=='__main__':
 tr=read('clean','train');va=read('clean','validation');y=va['y'];x0=va['x'];records=[];seeds=(670301,670307) if len(sys.argv)<2 else (673301,673307)
 cases=[(name,0,0.,read(name,'validation')['x']) for name in ('clean','shift','noise','other')]+[(k,s,a,expert.perturb('B',x0,tr['x'],m,s,a,k)) for s in seeds for a in (.01,.03,.08,.3,.9) for k in ('gain','offset','noise','sparse','student','drop')]
 for kind,seed,mag,x in cases:
  p=m.predict(x)
  with patch.object(dn,'combine',combine):q=m.predict(x)
  records.append(dict(kind=kind,seed=seed,magnitude=mag,parent=metric(y,p),candidate=metric(y,q)));print(kind,seed,mag,records[-1]['parent']['rmse'],records[-1]['candidate']['rmse'],flush=True)
 summary=dict(parent_mean=float(np.mean([r['parent']['rmse'] for r in records])),candidate_mean=float(np.mean([r['candidate']['rmse'] for r in records])),regressions=sum(r['candidate']['rmse']>r['parent']['rmse']+1e-8 for r in records),parent_worst=max(r['parent']['rmse'] for r in records),candidate_worst=max(r['candidate']['rmse'] for r in records),short_max_relative=max(r['candidate']['short_rmse']/r['parent']['short_rmse']-1 for r in records))
 (O/('B-conservative-temperature'+('-fresh' if len(sys.argv)>1 else '')+'.json')).write_text(json.dumps(dict(summary=summary,cases=records),indent=2));print(summary,flush=True)
