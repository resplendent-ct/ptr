"""Full official SDK replay with real public training and a declared fake host/model.

The model repeats the recorded v38 proposed route for each source round.
Eligibility may override the proposal; no new model sampling is performed. This
is not a Qwen quality test or an estimate of hidden competition points.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import sys,json,hashlib,time,argparse
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
p=argparse.ArgumentParser();p.add_argument('version');p.add_argument('key');p.add_argument('--rounds',type=int,default=10);p.add_argument('--parent');p.add_argument('--tag',default='');args=p.parse_args();key=args.key
SRC=ROOT/'artifacts'/('contest-abc-'+args.version);OUT=ROOT/'output/source_envelope_v42_20261126'/('replay-'+args.version+'-'+key+args.tag);OUT.mkdir(exist_ok=True)
sys.path[:0]=[str(SRC),str(SRC/'official-sdk')]
import contest_submission as app
from contest_harness.round import Round
from test_trial_offline import Wire
PACK={'A':'cpu-a-guide-20261110-v1','B':'cpu-b-rul-20261110-v1','C':'cpu-c-guide-20261110-v1'}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
class DecisionWire(Wire):
 def write(self,raw):
  frame=json.loads(raw)
  if frame['type']=='model_request':
   context=json.loads(frame['messages'][-1]['content']);policy=context.get('continuation_policy',{});eligible=policy.get('eligible_routes',list(context['plans']))
   official=json.loads((ROOT/'output/report_optimization_v39_20261126/official-v38-rounds.json').read_text());self.family=official[key][frame_round-1]['record']['proposed_family'] if frame_round<=10 else 'retain_parent';self.family=self.family if self.family=='retain_parent' or self.family in context['plans'] else (eligible[0] if eligible else 'retain_parent');self.context_bytes=len(json.dumps(context,separators=(',',':')).encode());self.output_limit=frame['max_tokens'];self.model_format=frame.get('response_format')
  return super().write(raw)
source=ROOT/PACK[key];parent=ROOT/args.parent if args.parent else source;state=None;history=[];records=[];started=time.monotonic();initial=sha(parent/'checkpoint.npz')
m=app.backend(key).load(parent/'checkpoint.npz')
with (source/'public/validation.jsonl').open() as f:validation=app.rows_data((json.loads(s) for s in f),m)
initial_metrics=app.measure(key,m,validation);os.environ['CONTEST_WORK']=str(OUT/'workspace')
for i in range(1,args.rounds+1):
 folder=OUT/str(i);folder.mkdir();digest=sha(parent/'checkpoint.npz');m=app.backend(key).load(parent/'checkpoint.npz')
 receipt={'artifact_id':'offline-parent-'+str(i),'artifact':{'checkpoint_paths':['checkpoint.npz'],'code_paths':[],'predict_argv':['python3','/app/harness.py','predict']},'files':[{'path':'checkpoint.npz','sha256':digest}]}
 frame=dict(protocol='contest.harness.workspace.v2',prompt='OFFLINE simulated host prompt',prompt_version='industrial-workspace-flexible-v3',dataset_key=key,round_index=i,model_name=app.EXPECTED_MODEL,max_output_tokens=4096,parent_checkpoint_sha256=digest,parent_artifact=receipt,artifacts=[receipt],task_contract={'task':m.meta['task'],'public_projection':{'train_path':str(source/'public/train.jsonl'),'validation_path':str(source/'public/validation.jsonl')}},resource_limits={'artifact_upload_protocol':'chunked-v1','artifact_bytes':512*1024*1024,'state_bytes':512*1024*1024,'candidate_upload_bytes_per_round':1024*1024*1024,'state_upload_bytes_per_round':512*1024*1024,'upload_chunk_bytes':1024*1024},state_path=str(state) if state else None,wall_seconds=660)
 frame_round=i;wire=DecisionWire(frame,folder,history,'retain_parent',validation);rnd=Round.start(reader=wire,writer=wire);rnd.parent.root=parent;app.train(rnd)
 assert wire.record and rnd._finished and wire.calls==1
 if wire.record['selected_artifact_id']==f'offline-candidate-{i}':parent=wire.candidate
 state=wire.state;record=json.loads((state/f'history-{key}.json').read_text())[-1]
 history.append(dict(id=f'offline-history-{i}',dataset_key=key,round_index=i,summary=record['decision']))
 result=dict(round=i,family=record['family'],metrics=app.measure(key,app.backend(key).load(parent/'checkpoint.npz'),validation),selected_checkpoint=str((parent/'checkpoint.npz').relative_to(ROOT)),selected_sha256=sha(parent/'checkpoint.npz'),training=record['training'],experiments=[dict(family=e['family'],accepted=e['accepted'],selected=e['training']['selected']) for e in record.get('experiments',[])],context_bytes=wire.context_bytes,output_limit=wire.output_limit,model_format=wire.model_format,timings=wire.record['configuration']['record'].get('timings'),model_calls=wire.calls,artifact_bytes=sum(sum(f['size_bytes'] for f in u['manifest']) for u in wire.uploads.values()))
 records.append(result)
 report=dict(scope='OFFLINE model/host simulation, actual official SDK and real public source training; not platform hidden results',version=args.version,dataset=key,initial_sha256=initial,initial_metrics=initial_metrics,rounds=records,seconds=time.monotonic()-started,paid_calls=0,platform_submissions=0)
 (OUT/'report.json').write_text(json.dumps(report,indent=2));print(key,i,result['family'],result['metrics'],[e['family'] for e in result['experiments']],flush=True)
assert sha((ROOT/args.parent if args.parent else source)/'checkpoint.npz')==initial
print('COMPLETE',args.version,key,flush=True)
