"""Actual SDK serialization and training, simulated local host/model replies."""
from common import *
import resource
from contest_harness.round import Round

from test_trial_offline import Wire
label=sys.argv[1];OUT=OUT/('sdk-'+label+os.environ.get('A_OUTPUT_SUFFIX',''));OUT.mkdir()
m,tr,va,splits=dataset();splits[10]=split(batch(10));parent=ROOT/'output/robust_methods_v54_20261128/sdk-candidate/2/candidate';state=None;history=[];records=[]
os.environ['CONTEST_WORK']=str(OUT/'workspace')
for i,b in enumerate((10,10),1):
 folder=OUT/str(i);folder.mkdir();train=combine([tr]+[splits[k][0] for k in range(3,b+1)]);validation=combine([va]+[splits[k][1] for k in range(3,b+1)])
 for name,data in (('train',train),('validation',validation)):
  with (folder/(name+'.jsonl')).open('w') as f:
   for j,(x,y) in enumerate(zip(data['x'],data['y'])):f.write(json.dumps(dict(id=f'anonymous-{name}-{j}',inputs=dict(features=x.tolist()),answer=m.meta['classes'][y]))+'\n')
 sha=hashlib.sha256((parent/'checkpoint.npz').read_bytes()).hexdigest()
 receipt=dict(artifact_id=f'offline-parent-{i}',artifact=dict(checkpoint_paths=['checkpoint.npz'],code_paths=[],predict_argv=['python3','/app/harness.py','predict']),files=[dict(path='checkpoint.npz',sha256=sha)])
 frame=dict(protocol='contest.harness.workspace.v2',prompt='Offline chronological public-source recovery',prompt_version='industrial-workspace-flexible-v3',dataset_key='A',round_index=i,model_name=app.EXPECTED_MODEL,max_output_tokens=4096,parent_checkpoint_sha256=sha,parent_artifact=receipt,artifacts=[receipt],task_contract=dict(task=m.meta['task'],public_projection=dict(train_path=str(folder/'train.jsonl'),validation_path=str(folder/'validation.jsonl'))),resource_limits=dict(artifact_upload_protocol='chunked-v1',artifact_bytes=512*1024**2,state_bytes=512*1024**2,candidate_upload_bytes_per_round=1024**3,state_upload_bytes_per_round=512*1024**2,upload_chunk_bytes=1024**2),state_path=str(state) if state else None,wall_seconds=660)
 family='margin_source_recovery'
 wire=Wire(frame,folder,history,family,validation);rnd=Round.start(reader=wire,writer=wire);rnd.parent.root=parent
 wall=time.monotonic();cpu=time.process_time();app.train(rnd);seconds=time.monotonic()-wall;cpu=time.process_time()-cpu
 assert wire.calls==1 and wire.record and rnd._finished
 if wire.record['selected_artifact_id']==f'offline-candidate-{i}':parent=wire.candidate
 state=wire.state;record=json.loads((state/'history-A.json').read_text())[-1];history.append(dict(id=f'offline-history-{i}',dataset_key='A',round_index=i,summary=record['decision']))
 from a_margin_guard import effective_count
 model=app.backend('A').load(parent/'checkpoint.npz');count=effective_count(model);assert count<=100000
 row=dict(batch=b,route=record['family'],checkpoint=str((parent/'checkpoint.npz').relative_to(ROOT)),validation=metrics(model,validation),current=metrics(model,splits[b][2]),historical={str(k):metrics(model,splits[k][2]) for k in range(3,b+1)},training=record['training'],wall_seconds=seconds,cpu_seconds=cpu,learned_parameters=count,checkpoint_bytes=(parent/'checkpoint.npz').stat().st_size,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024),model_calls=wire.calls)
 records.append(row);(OUT/'report.json').write_text(json.dumps(records,indent=2));print(label,b,row['current'],cpu,seconds,flush=True)
