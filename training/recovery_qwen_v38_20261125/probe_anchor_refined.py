from probe_risk import *
rows=[]
short=t['y'][(t['y']>=0)&(t['y']<=30)];anchor=float(np.median(short));print('SOURCE_ANCHOR',anchor,len(short),flush=True)
for seed,mag in ((1701,.2),(2903,.3)):
 g,b=transform('B',t,seed,mag,m);raw=m.predict(v['x']*g+b);baseline=metrics(raw)
 for low in (30.,120.,240.):
  for high in (240.*2**(i/4) for i in range(9)):
   for fraction in (0.,.03,.05,.1,.2):
    for kind in ('floor','constant','cap'):
     protected=np.maximum(raw,anchor) if kind=='floor' else np.minimum(raw,anchor) if kind=='cap' else np.full_like(raw,anchor)
     q=np.where((raw<=low)&(p<=high),protected+fraction*(p-protected),p);score=metrics(q)
     allowed=score['short_mae']<=baseline['short_mae']*1.03+1e-9 and score['short_rmse']<=baseline['short_rmse']*1.03+1e-9 and score['rmse']<=baseline['rmse']
     rows.append(dict(seed=seed,kind=kind,low=low,high=high,fraction=fraction,metrics=score,allowed=allowed))
 print('ANCHOR_BEST',seed,json.dumps(sorted([r for r in rows if r['seed']==seed and r['allowed']],key=lambda r:r['metrics']['mae'])[:8]),flush=True)
(OUT/'anchor-probe.json').write_text(json.dumps(dict(anchor=anchor,candidates=rows),indent=2))
