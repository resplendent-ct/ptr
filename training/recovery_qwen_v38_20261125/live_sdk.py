"""Matched ten-round real-SDK recurrence replay; explicit deterministic model surrogate."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import sys,json,time,hashlib,copy
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];version=sys.argv[1];key=sys.argv[2];SRC=ROOT/'artifacts'/('contest-abc-'+version);OUT=ROOT/'output/recovery_qwen_v38_20261125'/('live-sdk-'+version+'-'+key);OUT.mkdir()
sys.path[:0]=[str(SRC),str(SRC/'official-sdk')]
import contest_submission as app
from contest_harness.round import Round
from test_trial_offline import Wire
class DecisionWire(Wire):
 def write(self,raw):
  frame=json.loads(raw)
  if frame['type']!='model_request':return super().write(raw)
  if self.calls:raise RuntimeError('Live study permits one completed model request per round; malformed output is a failed round')
  assert frame['id']==self.sequence;self.sequence+=1;self.calls+=1
  self.context_bytes=len(frame['messages'][-1]['content'].encode())
  qdir=ROOT/'output/recovery_qwen_v38_20261125/qwen'
  offset=2 if version=='score-aligned-v37' else (4 if key=='B' else 7)
  reuse=False
  stem='request-04-base' if reuse else 'request-'+str(offset+self.frame['round_index']).zfill(2)+'-route'
  request=qdir/(stem+'.json')
  if reuse:
   frozen=json.loads(request.read_text());assert frozen['messages']==frame['messages'] and frozen['max_tokens']==frame['max_tokens']
  else:
   if request.exists():raise RuntimeError('Prior live request exists; no repeated call')
   request.write_text(json.dumps(dict(messages=frame['messages'],max_tokens=frame['max_tokens'],sdk_request=frame,sampler_kind='base' if version=='recovery-qwen-v38' else 'tuned'),indent=2))
  deadline=time.monotonic()+300
  response=qdir/(stem+'.response.json');error=qdir/(stem+'.error.json')
  while not response.exists():
   if error.exists() or time.monotonic()>deadline:raise RuntimeError('Live Qwen request failed or timed out; no automatic resubmission')
   time.sleep(.25)
  payload=json.loads(response.read_text());self.live=payload
  call_id='local-pytrio-'+hashlib.sha256(response.read_bytes()).hexdigest()[:24]
  completion=dict(choices=[dict(finish_reason='length' if payload['stop_reason'] in ('length','max_tokens') else 'stop',message=dict(content=payload['text']))],usage=dict(prompt_tokens=payload['prompt_tokens'],completion_tokens=payload['completion_tokens'],total_tokens=payload['prompt_tokens']+payload['completion_tokens']))
  self.queue.append(json.dumps(dict(type='model_response',id=frame['id'],call_id=call_id,response=completion))+'\n')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
pack={'A':'cpu-a-guide-20261110-v1','B':'cpu-b-rul-20261110-v1','C':'cpu-c-guide-20261110-v1'}[key];source=ROOT/pack;parent=ROOT/f'outputs/efficiency-v33-20261124/selected-{key}'
m=app.backend(key).load(parent/'checkpoint.npz');paths=[json.loads(p) for p in m.meta.get('raw_paths',m.meta['paths'])];data={};raw={}
for split in ('train','validation'):
 rows=[json.loads(l) for l in (source/'public'/f'{split}.jsonl').read_text().splitlines()];raw[split]=rows;data[split]=app.rows_data(rows,m)
regimes={'clean':data}
for name,seed in [('shift',2903),('other',12903)]:
 rng=np.random.default_rng(seed);d=data['train']['x'].shape[1];gain=np.ones(d);offset=np.zeros(d)
 if key=='A':gain=np.repeat(np.exp(rng.uniform(-.3,.3,16)),8);gain[np.arange(16)*8+1]=1
 elif key=='B':gain=np.exp(rng.uniform(-.3,.3,d))
 else:
  offset=rng.uniform(-.3,.3,d)*data['train']['x'].std(0)
  for i,p in enumerate(paths):
   if p[0][1]=='settings':offset[i]=0
 regimes[name]={split:dict(ds,x=ds['x']*gain+offset) for split,ds in data.items()}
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
for i,stage in enumerate(['clean','shift','shift'] if key=='B' else ['clean'],1):
 folder=OUT/str(i);folder.mkdir();validation=regimes[stage]['validation'];digest=sha(parent/'checkpoint.npz');m=app.backend(key).load(parent/'checkpoint.npz')
 receipt={'artifact_id':'offline-parent-'+str(i),'artifact':{'checkpoint_paths':['checkpoint.npz'],'code_paths':[],'predict_argv':['python3','/app/harness.py','predict']},'files':[{'path':'checkpoint.npz','sha256':digest}]}
 projection_root=source/'public' if stage=='clean' else OUT/stage
 frame=dict(protocol='contest.harness.workspace.v2',prompt='OFFLINE local recurrent-stage replay',prompt_version='industrial-workspace-flexible-v3',dataset_key=key,round_index=i,model_name=app.EXPECTED_MODEL,max_output_tokens=4096,parent_checkpoint_sha256=digest,parent_artifact=receipt,artifacts=[receipt],task_contract={'task':m.meta['task'],'public_projection':{'train_path':str(projection_root/'train.jsonl'),'validation_path':str(projection_root/'validation.jsonl')}},resource_limits={'artifact_upload_protocol':'chunked-v1','artifact_bytes':512*1024*1024,'state_bytes':512*1024*1024,'candidate_upload_bytes_per_round':1024*1024*1024,'state_upload_bytes_per_round':512*1024*1024,'upload_chunk_bytes':1024*1024},state_path=str(state) if state else None,wall_seconds=660)
 before=app.measure(key,m,validation);wire=DecisionWire(frame,folder,history,'retain_parent',validation);rnd=Round.start(reader=wire,writer=wire);rnd.parent.root=parent;tick=time.monotonic();cpu=time.process_time();app.train(rnd);elapsed=time.monotonic()-tick;cpu_elapsed=time.process_time()-cpu
 assert wire.record and rnd._finished and wire.calls==1
 if wire.record['selected_artifact_id']==f'offline-candidate-{i}':parent=wire.candidate
 state=wire.state;record=json.loads((state/f'history-{key}.json').read_text())[-1];history.append(dict(id=f'offline-history-{i}',dataset_key=key,round_index=i,summary=record['decision']))
 actual=app.backend(key).load(parent/'checkpoint.npz');after=app.measure(key,actual,validation);historical={name:dict(anchor=anchor,current=app.measure(key,actual,regimes[name]['validation'])) for name,anchor in seen.items() if name!=stage};seen.setdefault(stage,after)
 alignment=actual.meta.get('input_alignment') or {};effective_parameters=sum(v.size for v in actual.params.values())+sum(np.asarray(v).size for v in alignment.get('identity_model',{}).get('params',{}).values())+sum(np.asarray(v).size for v in alignment.get('identity_backbone',{}).values())+sum(np.asarray(v).size for e in alignment.get('memories',[]) for v in e['model']['params'].values())
 assert effective_parameters<=100000;assert (parent/'checkpoint.npz').stat().st_size<=16*1024*1024
 records.append(dict(qwen=dict(reused_identical_request=False,text=wire.live['text'],stop_reason=wire.live['stop_reason'],prompt_tokens=wire.live['prompt_tokens'],completion_tokens=wire.live['completion_tokens'],seconds=wire.live['seconds']),round=i,stage=stage,family=record['family'],before=before,after=after,clean_anchor=app.measure(key,actual,data['validation']),historical=historical,training=record['training'],training_wall_seconds=elapsed,training_process_cpu_seconds=cpu_elapsed,projection=record['projection'],upload_bytes={kind:sum(sum(f['size_bytes'] for f in u['manifest']) for u in wire.uploads.values() if u['kind']==kind) for kind in ('state','candidate')},context_bytes=wire.context_bytes,model_calls=wire.calls,uploads=len(wire.uploads),checkpoint=str((parent/'checkpoint.npz').relative_to(ROOT)),sha256=sha(parent/'checkpoint.npz'),effective_parameters=effective_parameters,checkpoint_bytes=(parent/'checkpoint.npz').stat().st_size))
 (OUT/'report.json').write_text(json.dumps(dict(scope='Local SDK adapter and actual training with real Qwen sampler; not official platform evaluation.',key=key,version=version,rounds=records,seconds=time.monotonic()-start),indent=2));print(key,i,stage,record['family'],after,flush=True)
assert len(records)==(3 if key=='B' else 1)
print('SDK COMPLETE',key,version,flush=True)
