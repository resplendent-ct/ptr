from common import *
from scoring import retention
report={}
for key in 'ABC':
 base,t,v=dataset(key);expected=base.predict(v['x']);r=json.loads((OUT/f'sdk-recovery-qwen-v38-{key}/report.json').read_text());seen=set();checks=[]
 for row in r['rounds']:
  p=ROOT/row['checkpoint']
  if str(p) not in seen:np.testing.assert_array_equal(app.backend(key).load(p).predict(v['x']),expected);seen.add(str(p))
  metric={'A':'accuracy','B':'mae','C':'rmse'}[key]
  for stage,h in row['historical'].items():
   passed=h['current'][metric]>=h['anchor'][metric]*.95 if key=='A' else h['current'][metric]<=h['anchor'][metric]*1.05+1e-12
   assert passed,(key,row['round'],stage)
  if key=='B':
   from continuation_policy import regression_ranges
   data=v
   if row['stage']!='clean':
    with (OUT/f'sdk-recovery-qwen-v38-B'/row['stage']/'validation.jsonl').open() as f:data=app.rows_data((json.loads(s) for s in f),base)
   parent=ROOT/(r['rounds'][row['round']-2]['checkpoint'] if row['round']>1 else 'outputs/efficiency-v33-20261124/selected-B/checkpoint.npz')
   before=regression_ranges(app.backend(key).load(parent).predict(data['x']),data['y'])[0];after=regression_ranges(app.backend(key).load(p).predict(data['x']),data['y'])[0]
   assert all(after[k]<=before[k]*1.03+1e-8 for k in ('mae','rmse'))
   checks.append(dict(round=row['round'],before=before,after=after))
 report[key]=dict(clean_bitwise=True,unique_selected_checkpoints=len(seen),history_guard_passed=True,short_life=checks,parameter_max=max(x['effective_parameters'] for x in r['rounds']),checkpoint_byte_max=max(x['checkpoint_bytes'] for x in r['rounds']))
(OUT/'sdk-verification.json').write_text(json.dumps(dict(passed=True,tasks=report),indent=2)+'\n');print('SDK VERIFIED',flush=True)
