from common import *
import adaptive_policy as ap,stage_recovery as sr
m,t,v=dataset('A');d=ap.diagnose('A',t,v,app.measure('A',m,v),[]);history=[dict(diagnosis=d)]
for seed,mag in ((1701,.2),(2903,.3)):
 g,b=transform('A',t,seed,mag,m);tr=dict(t,x=t['x']*g+b);val=dict(v,x=v['x']*g+b);diag=ap.diagnose('A',tr,val,app.measure('A',m,val),history)
 plans=sr.offer('A',m,app.plans_for('A',m,tr),diag,history);folder=OUT/f'A-calibration-{seed}';folder.mkdir()
 print('OFFER',list(plans),flush=True)
 result=app.execute('A',copy.deepcopy(m),tr,val,plans['sensor_recalibration'],folder,60)
 print(seed,result['best_epoch'],result['selected'],flush=True)
 if result['best_epoch']:
  selected=app.backend('A').load(folder/'checkpoint.npz');print('CLEAN',app.measure('A',selected,v),'bitwise',np.array_equal(selected.predict(v['x']),m.predict(v['x'])),flush=True)
