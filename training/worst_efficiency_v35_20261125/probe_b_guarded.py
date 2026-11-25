from common import *
m,t,v=dataset('B');x=t['x'];vx=v['x'];y=v['y'];base=m.predict(vx)
def met(p):
 e=p-y;a=e[y<=30];return dict(mae=float(abs(e).mean()),rmse=float(np.sqrt((e*e).mean())),short_mae=float(abs(a).mean()),short_rmse=float(np.sqrt((a*a).mean())))
report=[]
for seed,mag in ((1701,.2),(2903,.3)):
 g,b=transform('B',t,seed,mag,m);old=m.predict(vx*g+b);ref=met(old)
 for low in (30,60,120,240):
  for high in (160,240,500,750,1000,1e10):
   use=(old>low)|(base>high)
   for fraction in (0,.01,.03,.05,.1):
    alpha=np.where(use,1.,fraction);out=old+alpha*(base-old);r=met(out);r['allowed']=r['short_mae']<=ref['short_mae']*1.03 and r['short_rmse']<=ref['short_rmse']*1.03
    rec=dict(seed=seed,low=low,high=high,fraction=fraction,metrics=r);report.append(rec)
 allowed=sorted([r for r in report if r['seed']==seed and r['metrics']['allowed']],key=lambda r:r['metrics']['mae'])
 print(seed,'BEST',allowed[:8],flush=True)
(OUT/'B-numeric-guard.json').write_text(json.dumps(report,indent=2))
