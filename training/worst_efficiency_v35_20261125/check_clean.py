from common import *
report={}
for key in 'ABC':
 m,t,v=dataset(key);pred=m.predict(v['x']);old=np.load(ROOT/f'output/stage_recovery_v34_20261125/clean-stage-recovery-v34-{key}.npy');assert np.array_equal(pred,old)
 r=dict(frozen_bitwise_equal=True,metrics=app.measure(key,m,v),adapted={})
 for scenario in ('dev2','confirm1','confirm2'):
  rows=json.loads((OUT/f'worst-efficiency-v35-{key}-{scenario}/report.json').read_text())['rounds'];seen=set()
  for row in rows:
   if row['checkpoint'] in seen:continue
   seen.add(row['checkpoint']);n=app.backend(key).load(ROOT/row['checkpoint']);assert np.array_equal(n.predict(v['x']),pred),(key,scenario,row['round'])
  r['adapted'][scenario]=dict(all_selected_checkpoints_bitwise_equal=True,unique_checkpoints=len(seen))
 report[key]=r
(OUT/'clean-verification.json').write_text(json.dumps(report,indent=2));print('CLEAN BITWISE VERIFIED ABC',flush=True)
# Exact original short-life gates on the hard development transition, reloaded artifact.
r=json.loads((OUT/'sdk-worst-efficiency-v35-B/report.json').read_text());m,t,v=dataset('B');g,b=transform('B',t,2903,.3,m);raw=v['x']*g+b;mask=v['y']<=30
def metrics(model):
 e=(model.predict(raw)-v['y'])[mask];return dict(mae=float(abs(e).mean()),rmse=float(np.sqrt((e*e).mean())))
ref=metrics(m);checks=[]
for row in r['rounds']:
 if row['stage']!='shift':continue
 n=app.backend('B').load(ROOT/row['checkpoint']);met=metrics(n);assert all(met[k]<=ref[k]*1.03 for k in ref);checks.append(dict(round=row['round'],metrics=met))
(OUT/'B-short-life-guard.json').write_text(json.dumps(dict(reference=ref,max_ratio=1.03,rounds=checks,passed=True),indent=2));print('ORIGINAL SHORT LIFE GUARD VERIFIED',flush=True)
