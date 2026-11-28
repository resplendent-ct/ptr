"""Prediction-only fresh perturbation seeds, fixed before computing scores."""
from common import *
spec=dict(seeds=[761621,769627],magnitudes=[.02,.1,.35,.6],kinds=['sensor_signal_gain','sensor_all_gain','relative_noise','offset'],batches=[8,9,10],checkpoint_split_seed=739597,uses_validation_to_fit=False)
(OUT/'late-chronological-stress-plan.json').write_text(json.dumps(spec,indent=2))
reports={label:json.loads((OUT/f'frozen-739597-{label}/report.json').read_text()) for label in ('baseline','candidate')}
from a_margin_guard import compact_meta
rows=[]
for b in spec['batches']:
 d=batch(b);q=d['x'].astype('<f8').copy();q[q==0]=0.
 buckets=np.array([int(hashlib.sha256(b'739597'+row.tobytes()).hexdigest()[:16],16)/2**64 for row in q])
 data=subset(d,buckets>=.4);source=subset(d,buckets<.32);models={label:app.backend('A').load(ROOT/next(r['checkpoint'] for r in rs if r['batch']==b)) for label,rs in reports.items()}
 for model in models.values():
  if model.meta.get('a_margin_guard'):
   ref=model.meta['a_margin_guard']['reference'];ref['meta']=compact_meta(ref['meta']);model.validate()
 for seed in spec['seeds']:
  for mag in spec['magnitudes']:
   for kind in spec['kinds']:
    rng=np.random.default_rng(seed);x=data['x'].copy();shape=x.shape
    if kind.startswith('sensor_'):
     gain=np.repeat(np.exp(rng.uniform(-mag,mag,16)),8)
     if kind=='sensor_signal_gain':gain[np.arange(16)*8+1]=1.
     x*=gain
    elif kind=='relative_noise':x*=np.exp(rng.uniform(-mag,mag,shape))
    else:x+=rng.uniform(-mag,mag,shape[1])*source['x'].std(0)
    scores={label:metrics(model,dict(data,x=x)) for label,model in models.items()}
    rows.append(dict(batch=b,seed=seed,magnitude=mag,kind=kind,**scores))
  print('stress',b,seed,'complete',flush=True)
summary={}
for key in ('macro_f1','accuracy'):
 a=np.array([r['baseline'][key] for r in rows]);b=np.array([r['candidate'][key] for r in rows])
 summary[key]=dict(old_mean=float(a.mean()),new_mean=float(b.mean()),old_worst=float(a.min()),new_worst=float(b.min()),regressing_cases=int(np.count_nonzero(b<a-1e-12)))
 summary[key]['aggregate_passed']=bool(b.mean()>=a.mean()-1e-12 and b.min()>=a.min()-1e-12)
(OUT/'late-chronological-stress.json').write_text(json.dumps(dict(spec=spec,cases=rows,summary=summary),indent=2));print(json.dumps(summary),flush=True)
