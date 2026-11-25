import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import sys,json,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'output/recovery_qwen_v38_20261125';SRC=ROOT/'artifacts/contest-abc-recovery-qwen-v38';sys.path[:0]=[str(SRC),str(SRC/'official-sdk')]
import contest_submission as app
from common import dataset
from scoring import summarize
report=dict(clean={},short_life={},historical={},limits={},startup={},passed=False)
for key in 'ABC':
 m,t,v=dataset(key);original=m.predict(v['x']);checked=set();limits=[];clean_count=0
 for p in sorted(OUT.glob(f'recovery-qwen-v38-{key}-*/report.json')):
  r=json.loads(p.read_text());s=summarize(r)
  report['historical'][p.parent.name]=dict(minimum_retention=s['historical_min_retention'],within_five_percent=s['historical_all_within_five_percent'])
  # A retains its established branch routing; regression memory must keep all seen regimes.
  assert s['historical_all_within_five_percent'],('historical',p.parent.name,s['historical_min_retention'])
  if key=='B':
   rows=[]
   for row in r['rounds']:
    b=row['short_life']['before'];a=row['short_life']['after'];ok=all(a[k]<=b[k]*1.03+1e-8 for k in ('mae','rmse'));assert ok,(p.parent.name,row['round'],'short life')
    rows.append(dict(round=row['round'],stage=row['stage'],before=b,after=a))
   report['short_life'][p.parent.name]=rows
  for row in r['rounds']:
   cp=ROOT/row['checkpoint']
   if str(cp) in checked:continue
   checked.add(str(cp));n=app.backend(key).load(cp);np.testing.assert_array_equal(n.predict(v['x']),original);clean_count+=1
   state=n.meta.get('input_alignment') or {};count=sum(a.size for a in n.params.values())+sum(np.asarray(a).size for a in state.get('identity_model',{}).get('params',{}).values())+sum(np.asarray(a).size for a in state.get('identity_backbone',{}).values())+sum(np.asarray(a).size for e in state.get('memories',[]) for a in e['model']['params'].values())
   count+=sum('floor' in (entry.get('risk_blend') or {}) for entry in [state]+state.get('memories',[]))
   import zipfile
   with zipfile.ZipFile(cp) as z:expanded=sum(x.file_size for x in z.infolist())
   assert count<=100000 and cp.stat().st_size<=16*1024*1024 and expanded<=16*1024*1024
   limits.append(dict(checkpoint=str(cp.relative_to(ROOT)),parameters_including_frozen_copies=count,bytes=cp.stat().st_size,expanded_bytes=expanded,memories=len(state.get('memories',[]))))
 report['clean'][key]=dict(selected_checkpoints=clean_count,full_validation_rows=len(v['y']),bitwise_equal=True)
 report['limits'][key]=dict(max_parameters=max(x['parameters_including_frozen_copies'] for x in limits),max_bytes=max(x['bytes'] for x in limits),max_expanded_bytes=max(x['expanded_bytes'] for x in limits),checkpoints=limits)
 old=json.loads((ROOT/f'output/score_aligned_v37_20261125/replay-score-aligned-v37-{key}-start/report.json').read_text());new=json.loads((OUT/f'replay-recovery-qwen-v38-{key}-start/report.json').read_text());assert len(new['rounds'])==10
 for a,b in zip(old['rounds'],new['rounds']):assert a['metrics']==b['metrics'],('startup',key,b['round'])
 a=app.backend(key).load(ROOT/old['rounds'][-1]['selected_checkpoint']);b=app.backend(key).load(ROOT/new['rounds'][-1]['selected_checkpoint'])
 assert a.meta==b.meta
 for group in ('params','first','second'):
  assert set(getattr(a,group))==set(getattr(b,group))
  for k,x in getattr(a,group).items():np.testing.assert_array_equal(x,getattr(b,group)[k])
 for k in ('mean','scale'):np.testing.assert_array_equal(getattr(a,k),getattr(b,k))
 report['startup'][key]=dict(rounds=10,metrics_unchanged=True,weights_and_optimizer_bitwise_equal=True,metadata_equal=True,encoding_may_differ=True)
report['passed']=True;(OUT/'guard-verification.json').write_text(json.dumps(report,indent=2)+'\n');print('GUARDS VERIFIED',flush=True)
