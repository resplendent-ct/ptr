"""Matched ten-round real-SDK recurrence replay; explicit deterministic model surrogate."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import sys,json,time,hashlib,copy,resource
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];version=sys.argv[1];key=sys.argv[2];SRC=Path('/tmp/replay-source');import shutil;shutil.copytree(ROOT/'artifacts'/('contest-abc-'+version),SRC,ignore=shutil.ignore_patterns('__pycache__','_c_fast_native.so'));(SRC/'_c_fast_native.so').symlink_to('/app/_c_fast_native.so');OUT=ROOT/'output/efficient_runtime_v79_20261130'/('sdk-'+version+'-'+key+(sys.argv[3] if len(sys.argv)>3 else ''));OUT.mkdir()
sys.path[:0]=[str(SRC),str(SRC/'official-sdk')]
import contest_submission as app
from contest_harness.round import Round
sys.path.append(str(ROOT/'artifacts/contest-abc-bc-consistency-v55'))
from test_trial_offline import Wire
class DecisionWire(Wire):
 def write(self,raw):
  frame=json.loads(raw)
  if frame['type']=='model_request':
   context=json.loads(frame['messages'][-1]['content']);eligible=context['continuation_policy']['eligible_routes'];self.family=eligible[0] if eligible else 'retain_parent';self.context_bytes=len(frame['messages'][-1]['content'].encode())
  return super().write(raw)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
pack={'A':'cpu-a-guide-20261110-v1','B':'cpu-b-rul-20261110-v1','C':'cpu-c-guide-20261110-v1'}[key];source=ROOT/pack;parent=source
if os.environ.get('WARM_PARENT'):
 parent=ROOT/os.environ['WARM_PARENT']
m=app.backend(key).load(parent/'checkpoint.npz');paths=[json.loads(p) for p in m.meta.get('raw_paths',m.meta['paths'])];data={};raw={}
for split in ('train','validation'):
 rows=[json.loads(l) for l in (source/'public'/f'{split}.jsonl').read_text().splitlines()];rows=[{k:v for k,v in row.items() if k!='meta'} for row in rows];raw[split]=rows;data[split]=app.rows_data(rows,m)
regimes={'clean':data}
(OUT/'clean').mkdir()
for split,rows in raw.items():
 (OUT/'clean'/f'{split}.jsonl').write_text(''.join(json.dumps(row,separators=(',',':'))+'\n' for row in rows))
stress_seeds=[int(x) for x in os.environ.get('LOCAL_STRESS_SEEDS','2903,12903').split(',')]
assert len(stress_seeds)==2
for name,seed in zip(['shift','other','noise'],[stress_seeds[0],stress_seeds[1],stress_seeds[0]+37]):
 rng=np.random.default_rng(seed);d=data['train']['x'].shape[1];gain=np.ones(d);offset=np.zeros(d)
 if key=='A':gain=np.repeat(np.exp(rng.uniform(-.3,.3,16)),8);gain[np.arange(16)*8+1]=1
 elif key=='B':gain=np.exp(rng.uniform(-.3,.3,d))
 else:
  offset=rng.uniform(-.3,.3,d)*data['train']['x'].std(0)
  for i,p in enumerate(paths):
   if p[0][1]=='settings':offset[i]=0
 regimes[name]={split:dict(ds,x=ds['x']*gain+offset) for split,ds in data.items()}
 if os.environ.get('MEMORY_GAIN_TEST') and name=='other':
  sensor_mask=np.array([p[0][1]!='settings' or key!='C' for p in paths],dtype=float)
  noise_rng=np.random.default_rng(int(os.environ.get('GAIN_SEED',seed)))
  stress_gain=np.exp(noise_rng.uniform(-1,1,(1,d))*float(os.environ.get('GAIN_MAGNITUDE','.3'))*sensor_mask)
  regimes[name]={split:dict(ds,x=ds['x']*stress_gain) for split,ds in data.items()}
 if name=='noise':
  for split,ds in data.items():
   noise=np.random.default_rng(seed+(0 if split=='train' else 101)).normal(size=ds['x'].shape)*data['train']['x'].std(0)*.03
   if key=='C':
    for j,path in enumerate(paths):
     if path[0][1]=='settings':noise[:,j]=0
   regimes[name][split]=dict(ds,x=ds['x']+noise)
 (OUT/name).mkdir()
 for split in ('train','validation'):
  with (OUT/name/f'{split}.jsonl').open('w') as f:
   for row,x in zip(raw[split],regimes[name][split]['x']):
    changed=copy.deepcopy(row)
    for path,value in zip(paths,x):
     obj=changed['inputs']
     for _,token in path[:-1]:obj=obj[token]
     obj[path[-1][1]]=float(value)
    f.write(json.dumps(changed,separators=(',',':'))+'\n')
state=None;history=[];records=[];seen={};os.environ['CONTEST_WORK']=str(OUT/'workspace');start=time.monotonic()
round_limit=int(os.environ.get('SDK_ROUND_LIMIT','10'))
for i,stage in enumerate(['clean','clean','shift','shift','noise','noise','other','other','clean','clean'][:round_limit],1):
 folder=OUT/str(i);folder.mkdir();validation=regimes[stage]['validation'];digest=sha(parent/'checkpoint.npz');m=app.backend(key).load(parent/'checkpoint.npz')
 receipt={'artifact_id':'offline-parent-'+str(i),'artifact':{'checkpoint_paths':['checkpoint.npz'],'code_paths':[],'predict_argv':['python3','/app/harness.py','predict']},'files':[{'path':'checkpoint.npz','sha256':digest}]}
 projection_root=OUT/stage
 frame=dict(protocol='contest.harness.workspace.v2',prompt='OFFLINE local recurrent-stage replay',prompt_version='industrial-workspace-flexible-v3',dataset_key=key,round_index=i,model_name=app.EXPECTED_MODEL,max_output_tokens=4096,parent_checkpoint_sha256=digest,parent_artifact=receipt,artifacts=[receipt],task_contract={'task':m.meta['task'],'public_projection':{'train_path':str(projection_root/'train.jsonl'),'validation_path':str(projection_root/'validation.jsonl')}},resource_limits={'artifact_upload_protocol':'chunked-v1','artifact_bytes':512*1024*1024,'state_bytes':512*1024*1024,'candidate_upload_bytes_per_round':1024*1024*1024,'state_upload_bytes_per_round':512*1024*1024,'upload_chunk_bytes':1024*1024},state_path=str(state) if state else None,wall_seconds=660)
 original=app.backend(key).load(source/'checkpoint.npz');original_metrics=app.measure(key,original,validation)
 before=app.measure(key,m,validation);wire=DecisionWire(frame,folder,history,'retain_parent',validation);rnd=Round.start(reader=wire,writer=wire);rnd.parent.root=parent;tick=time.monotonic();cpu=time.process_time();app.train(rnd);elapsed=time.monotonic()-tick;cpu_elapsed=time.process_time()-cpu
 assert wire.record and rnd._finished and wire.calls==1
 if wire.record['selected_artifact_id']==f'offline-candidate-{i}':parent=wire.candidate
 state=wire.state;record=json.loads((state/f'history-{key}.json').read_text())[-1];history.append(dict(id=f'offline-history-{i}',dataset_key=key,round_index=i,summary=record['decision']))
 actual=app.backend(key).load(parent/'checkpoint.npz');after=app.measure(key,actual,validation);historical={name:dict(anchor=anchor,current=app.measure(key,actual,regimes[old_stage]['validation'])) for name,(old_stage,anchor) in seen.items()};
 if i%2==0:seen[str((i-1)//2+1)]=(stage,after)
 alignment=actual.meta.get('input_alignment') or {};effective_parameters=sum(v.size for v in actual.params.values())+sum(np.asarray(v).size for v in alignment.get('identity_model',{}).get('params',{}).values())+sum(np.asarray(v).size for v in alignment.get('identity_backbone',{}).values())+sum(np.asarray(v).size for e in alignment.get('memories',[]) for v in e['model']['params'].values())
 effective_parameters+=sum('floor' in (e.get('risk_blend') or {}) for e in [alignment]+alignment.get('memories',[]));assert effective_parameters<=100000;assert (parent/'checkpoint.npz').stat().st_size<=16*1024*1024
 records.append(dict(round=i,stage=stage,family=record['family'],before=before,after=after,original_baseline=original_metrics,clean_anchor=app.measure(key,actual,data['validation']),historical=historical,training=record['training'],training_wall_seconds=elapsed,training_process_cpu_seconds=cpu_elapsed,projection=record['projection'],upload_bytes={kind:sum(sum(f['size_bytes'] for f in u['manifest']) for u in wire.uploads.values() if u['kind']==kind) for kind in ('state','candidate')},context_bytes=wire.context_bytes,model_calls=wire.calls,uploads=len(wire.uploads),checkpoint=str((parent/'checkpoint.npz').relative_to(ROOT)),sha256=sha(parent/'checkpoint.npz'),stage_index=(i-1)//2+1,stage_end=i%2==0,score_expert=actual.meta.get('source_score_expert',{}).get('amount'),effective_parameters=effective_parameters,checkpoint_bytes=(parent/'checkpoint.npz').stat().st_size))
 records[-1]['shortlife']=app.measure(key,actual,dict(validation,x=validation['x'][validation['y']<=30],y=validation['y'][validation['y']<=30]))
 records[-1]['harness_peak_rss_bytes']=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*(1 if sys.platform=='darwin' else 1024)
 records[-1]['active_model_branches']=[k for k in actual.meta if any(t in k for t in ['quantile','spectral','energy','risk','residual','alignment'])]
 (OUT/'report.json').write_text(json.dumps(dict(scope=('Warm-start integration replay; ' if os.environ.get('WARM_PARENT') else '')+'Local real SDK and actual training; 5 explicit stages, 2 rounds per stage, stage-end selected artifacts only. Deterministic planner surrogate. No paid or platform calls.',key=key,version=version,stress_seeds=stress_seeds,initial_checkpoint=str((ROOT/os.environ['WARM_PARENT']/'checkpoint.npz') if os.environ.get('WARM_PARENT') else source/'checkpoint.npz'),initial_sha256=sha((ROOT/os.environ['WARM_PARENT']/'checkpoint.npz') if os.environ.get('WARM_PARENT') else source/'checkpoint.npz'),rounds=records,seconds=time.monotonic()-start),indent=2));print(key,i,stage,record['family'],after,flush=True)
assert len(records)==round_limit
print('SDK COMPLETE',key,version,flush=True)
