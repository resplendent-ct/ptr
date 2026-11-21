"""Official SDK round replay with simulated model/host, actual source training."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import sys,json,hashlib,copy,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];PKG=ROOT/'artifacts/contest-abc-platform-v21';OUT=ROOT/'output/platform_margin_v21_20261121'
sys.path[:0]=[str(PKG),str(PKG/'official-sdk')]
import contest_submission as app
from contest_harness.round import Round
from test_trial_offline import Wire
PACK={'A':'cpu-a-guide-20261110-v1','B':'cpu-b-rul-20261110-v1','C':'cpu-c-guide-20261110-v1'}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
class DecisionWire(Wire):
    def write(self,raw):
        frame=json.loads(raw)
        if frame['type']=='model_request':
            context=json.loads(frame['messages'][-1]['content']);assessment=context.get('continuation_policy',{});eligible=assessment.get('eligible_routes',list(context['plans']))
            self.family=eligible[0] if eligible else 'retain_parent'
        return super().write(raw)
def run(key):
    dest=OUT/f'replay-{key}.json'
    if dest.exists():raise FileExistsError(dest)
    source=ROOT/PACK[key];work=OUT/'replay'/key;work.mkdir(parents=True,exist_ok=True);os.environ['CONTEST_WORK']=str(work/'workspace')
    initial=sha(source/'checkpoint.npz');parent=source;state=None;history=[];records=[];started=time.monotonic()
    rows=[json.loads(x) for x in (source/'public/validation.jsonl').read_text().splitlines() if x];m=app.backend(key).load(source/'checkpoint.npz');validation=app.rows_data(rows,m)
    for i in range(1,11):
        folder=work/f'round-{i}';folder.mkdir();digest=sha(parent/'checkpoint.npz');m=app.backend(key).load(parent/'checkpoint.npz')
        receipt={'artifact_id':'offline-parent-'+str(i),'artifact':{'checkpoint_paths':['checkpoint.npz'],'code_paths':[],'predict_argv':['python3','/app/harness.py','predict']},'files':[{'path':'checkpoint.npz','sha256':digest}]}
        frame=dict(protocol='contest.harness.workspace.v2',prompt='OFFLINE simulated host prompt',prompt_version='industrial-workspace-flexible-v3',dataset_key=key,round_index=i,model_name=app.EXPECTED_MODEL,max_output_tokens=1024,parent_checkpoint_sha256=digest,parent_artifact=receipt,artifacts=[receipt],task_contract={'task':m.meta['task'],'public_projection':{'train_path':str(source/'public/train.jsonl'),'validation_path':str(source/'public/validation.jsonl')}},resource_limits={'artifact_upload_protocol':'chunked-v1','artifact_bytes':512*1024*1024,'state_bytes':512*1024*1024,'candidate_upload_bytes_per_round':1024*1024*1024,'state_upload_bytes_per_round':512*1024*1024,'upload_chunk_bytes':1024*1024},state_path=str(state) if state else None,wall_seconds=660)
        wire=DecisionWire(frame,folder,history,'retain_parent',validation);rnd=Round.start(reader=wire,writer=wire);rnd.parent.root=parent;app.train(rnd)
        assert wire.record and rnd._finished and wire.calls==1
        if wire.record['selected_artifact_id']==f'offline-candidate-{i}':parent=wire.candidate
        state=wire.state;record=json.loads((state/f'history-{key}.json').read_text())[-1]
        history.append(dict(id=f'offline-history-{i}',dataset_key=key,round_index=i,summary=record['decision']))
        result=dict(round=i,route=record['family'],selected_checkpoint=str((parent/'checkpoint.npz').relative_to(ROOT)),checkpoint_sha256=sha(parent/'checkpoint.npz'),metrics=app.measure(key,app.backend(key).load(parent/'checkpoint.npz'),validation),training=record['training'],model_calls=wire.calls,history_ids=wire.record['history_ids']);records.append(result)
        print(key,i,record['family'],result['metrics'],'epochs',record['training']['epochs'] if record['training'] else 0,flush=True)
    assert sha(source/'checkpoint.npz')==initial
    report=dict(scope='OFFLINE simulated host and model receipts; real SDK frames, source-only training and public validation. Not platform run.',dataset=key,initial_sha256=initial,rounds=records,selected_checkpoint=str((parent/'checkpoint.npz').relative_to(ROOT)),selected_sha256=sha(parent/'checkpoint.npz'),source_rows=sum(1 for _ in (source/'public/train.jsonl').open()),seconds=time.monotonic()-started,paid_calls=0,platform_submissions=0)
    if key=='A':
        m=app.backend('A').load(parent/'checkpoint.npz');new=[json.loads(x) for x in (ROOT/'data/local-temporal-validation-20261121/validation.jsonl').read_text().splitlines() if x];d=app.rows_data(new,m);report['local_temporal_development']=app.measure('A',m,d)
        report['temporal_data_used_by_runtime']=False;report['sealed_test_scored']=False
    app.write_json(dest,report);print('COMPLETE',key,report.get('local_temporal_development',{}),flush=True)
if __name__=='__main__':run(sys.argv[1])
