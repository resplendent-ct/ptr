from common import *
import itertools
m,t,v=dataset('B');x=t['x'];vx=v['x'];y=v['y']
# Anatomical feature families fixed from numeric schema; not row/cohort identities.
families={'energy':[0,1,2,17,18,19],'frequency':[4,14,16,21,31,33],'shape':[3,5,6,7,12,13,15,20,22,23,24,29,30,32],'amplitude':[8,9,10,11,25,26,27,28]}
def met(p):
 e=p-y;a=e[y<=30];return dict(mae=float(abs(e).mean()),rmse=float(np.sqrt((e*e).mean())),short_mae=float(abs(a).mean()),short_rmse=float(np.sqrt((a*a).mean())))
report=[]
for seed,mag in ((1701,.2),(2903,.3)):
 g,b=transform('B',t,seed,mag,m);shift=vx*g+b;old=m.predict(shift);ref=met(old)
 for mask in itertools.product((0,.5,1.),repeat=4):
  frac=np.zeros(34)
  for strength,ids in zip(mask,families.values()):frac[ids]=strength
  corrected=shift+(vx-shift)*frac;pred=m.predict(corrected);r=met(pred);r['allowed']=r['mae']<ref['mae'] and r['rmse']<=ref['rmse'] and r['short_mae']<=ref['short_mae']*1.03 and r['short_rmse']<=ref['short_rmse']*1.03
  rec=dict(seed=seed,strengths=mask,metrics=r);report.append(rec)
 allowed=sorted([r for r in report if r['seed']==seed and r['metrics']['allowed']],key=lambda r:r['metrics']['mae']);print('ALLOWED',seed,allowed[:5],flush=True)
(OUT/'B-partial-probe.json').write_text(json.dumps(dict(families=families,candidates=report),indent=2))
