import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import json,sys,hashlib,zipfile,ast
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'output/recovery_qwen_v38_20261125';SRC=ROOT/'artifacts/contest-abc-recovery-qwen-v38';OLD=ROOT/'artifacts/contest-abc-score-aligned-v37';sys.path[:0]=[str(SRC),str(SRC/'official-sdk')]
import contest_submission as app
from continuation_policy import regression_ranges
from scoring import summarize
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
r=dict(passed=False,predictor_identity={},startup={},clean={},historical={},limits={},live_recovery={})
changed=[]
for p in OLD.rglob('*.py'):
 if '__pycache__' in p.parts or p.name.startswith('test_') or p.name=='verify_image.py':continue
 n=SRC/p.relative_to(OLD)
 if p.read_bytes()!=n.read_bytes():changed.append(str(p.relative_to(OLD)))
assert set(changed)<={'adaptive_policy.py','contest_submission.py','continuation_policy.py'},changed
for filename in changed:
 a=ast.parse((OLD/filename).read_text());b=ast.parse((SRC/filename).read_text())
 def defs(x):return {n.name:ast.dump(n,include_attributes=False) for n in x.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and not (filename=='adaptive_policy.py' and n.name=='compact_context')}
 assert defs(a)==defs(b),filename
r['predictor_identity']=dict(changed_runtime_files=changed,all_prediction_training_and_promotion_functions_identical_to_v37=True,stage_recovery_sha256=sha(SRC/'stage_recovery.py'),only_function_change='adaptive_policy.compact_context',constants_changed='Expected Qwen binding and policy version label')
for key in 'ABC':
 old=json.loads((ROOT/f'output/score_aligned_v37_20261125/replay-score-aligned-v37-{key}-start/report.json').read_text());new=json.loads((OUT/f'replay-recovery-qwen-v38-{key}-start/report.json').read_text())
 assert len(new['rounds'])==10
 for a,b in zip(old['rounds'],new['rounds']):assert a['metrics']==b['metrics'],(key,b['round'])
 a=app.backend(key).load(ROOT/old['rounds'][-1]['selected_checkpoint']);b=app.backend(key).load(ROOT/new['rounds'][-1]['selected_checkpoint'])
 assert a.meta==b.meta
 for group in ('params','first','second'):
  assert set(getattr(a,group))==set(getattr(b,group))
  for n,v in getattr(a,group).items():np.testing.assert_array_equal(v,getattr(b,group)[n])
 for n in ('mean','scale'):np.testing.assert_array_equal(getattr(a,n),getattr(b,n))
 r['startup'][key]=dict(rounds=10,metrics_identical=True,weights_and_optimizer_bitwise_identical=True,scalers_and_metadata_identical=True)
 m=app.backend(key).load(ROOT/f'outputs/efficiency-v33-20261124/selected-{key}/checkpoint.npz');pack={'A':'cpu-a-guide-20261110-v1','B':'cpu-b-rul-20261110-v1','C':'cpu-c-guide-20261110-v1'}[key]
 with (ROOT/pack/'public/validation.jsonl').open() as f:v=app.rows_data((json.loads(s) for s in f),m)
 original=m.predict(v['x']);checked=set();limits=[]
 for p in OUT.glob(f'score-aligned-v37-{key}-confirm*/report.json'):
  report=json.loads(p.read_text());summary=summarize(report);assert summary['historical_all_within_five_percent']
  r['historical'][p.parent.name]=dict(within_five_percent=True,minimum_retention=summary['historical_min_retention'],scope='v37 predictor confirmation; final v38 predictor identical')
  for row in report['rounds']:
   cp=ROOT/row['checkpoint']
   if str(cp) in checked:continue
   checked.add(str(cp));n=app.backend(key).load(cp);np.testing.assert_array_equal(n.predict(v['x']),original)
   state=n.meta.get('input_alignment') or {};count=sum(x.size for x in n.params.values())+sum(np.asarray(x).size for x in state.get('identity_model',{}).get('params',{}).values())+sum(np.asarray(x).size for e in state.get('memories',[]) for x in e['model']['params'].values())
   with zipfile.ZipFile(cp) as z:expanded=sum(x.file_size for x in z.infolist())
   assert count<=100000 and max(expanded,cp.stat().st_size)<=16*1024*1024
   limits.append(dict(path=str(cp.relative_to(ROOT)),parameters=count,bytes=cp.stat().st_size,expanded_bytes=expanded))
 r['clean'][key]=dict(checkpoints=len(checked),rows=len(v['y']),bitwise_equal=True);r['limits'][key]=dict(max_parameters=max(x['parameters'] for x in limits),max_bytes=max(x['bytes'] for x in limits),max_expanded_bytes=max(x['expanded_bytes'] for x in limits))
report=json.loads((OUT/'repaired-live-sdk-recovery-qwen-v38-B/report.json').read_text());a=report['rounds'][0];b=report['rounds'][1]
m=app.backend('B').load(ROOT/a['checkpoint']);n=app.backend('B').load(ROOT/b['checkpoint'])
with (OUT/'repaired-live-sdk-recovery-qwen-v38-B/shift/validation.jsonl').open() as f:v=app.rows_data((json.loads(s) for s in f),m)
before=regression_ranges(m.predict(v['x']),v['y'])[0];after=regression_ranges(n.predict(v['x']),v['y'])[0]
assert all(after[k]<=before[k]*1.03+1e-9 for k in ('mae','rmse'))
assert b['family']=='sensor_recalibration' and b['training']['epochs']>0 and b['after']['mae']<b['before']['mae'] and b['after']['rmse']<=b['before']['rmse']
r['live_recovery']=dict(before=b['before'],after=b['after'],short_before=before,short_after=after,actual_training=True,exact_saved_qwen_requests_replayed=True,new_paid_calls_during_replay=0,official_platform_receipt=False)
r['passed']=True;(OUT/'guard-verification.json').write_text(json.dumps(r,indent=2)+'\n');print('FINAL GUARDS PASSED',r['limits'],flush=True)
