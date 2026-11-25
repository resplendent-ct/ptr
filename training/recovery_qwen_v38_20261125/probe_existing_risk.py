from probe_risk import *
import source_life_risk
if m.meta.get('source_life_risk'):
 a,b,_=source_life_risk.heads(m,v['x']);classifiers['existing750']=a;classifiers['existing160']=b
rows=[]
for name,prob in {k:v for k,v in classifiers.items() if k=='existing750'}.items():
 print('PROB',name,'short',np.quantile(prob[y<=30],[0,.1,.5,.9,1]).tolist(),'long',np.quantile(prob[y>500],[0,.1,.5,.9,1]).tolist(),flush=True)
for seed,mag in ((1701,.2),(2903,.3)):
 g,b=transform('B',t,seed,mag,m);raw=m.predict(v['x']*g+b);baseline=metrics(raw)
 for name,prob in {k:v for k,v in classifiers.items() if k=='existing750'}.items():
  for threshold in (.5,.75,.8,.85,.9,.95):
   for high in (285.40970760065306,480.,960.):
    q=np.where((prob>=threshold)&(raw<=240)&(p<=high),raw+.05*(p-raw),p);score=metrics(q)
    allowed=score['short_mae']<=baseline['short_mae']*1.03+1e-9 and score['short_rmse']<=baseline['short_rmse']*1.03+1e-9 and score['rmse']<=baseline['rmse']
    rows.append(dict(seed=seed,name=name,threshold=threshold,high=high,metrics=score,allowed=allowed))
 print('PROB_BEST',seed,json.dumps(sorted([r for r in rows if r['seed']==seed and r['allowed']],key=lambda r:r['metrics']['mae'])[:8]),flush=True)
(OUT/'probability-probe.json').write_text(json.dumps(rows,indent=2))
