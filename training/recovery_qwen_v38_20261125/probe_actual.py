from common import *
import adaptive_policy as ap,stage_recovery as sr
m,t,v=dataset('B');d=ap.diagnose('B',t,v,app.measure('B',m,v),[]);history=[dict(diagnosis=d)]
report=[]
for seed,mag in ((1701,.2),(2903,.3)):
 g,b=transform('B',t,seed,mag,m);tr=dict(t,x=t['x']*g+b);val=dict(v,x=v['x']*g+b);diag=ap.diagnose('B',tr,val,app.measure('B',m,val),history)
 plans=sr.offer('B',m,app.plans_for('B',m,tr),diag,history);folder=OUT/f'B-calibration-{seed}';folder.mkdir(exist_ok=False)
 result=app.execute('B',copy.deepcopy(m),tr,val,plans['sensor_recalibration'],folder,60)
 print(seed,result['best_epoch'],result['selected'],result.get('risk_preservation_search'),flush=True)
 if result['best_epoch']:
  selected=app.backend('B').load(folder/'checkpoint.npz');clean=app.measure('B',selected,v);print('CLEAN',clean,'bitwise',np.array_equal(selected.predict(v['x']),m.predict(v['x'])),flush=True)
  report.append(dict(seed=seed,result=result,clean=clean))
(OUT/'B-final-probe.json').write_text(json.dumps(report,indent=2))
