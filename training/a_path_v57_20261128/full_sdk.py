"""Ten-round local SDK replay from the verified official initial checkpoint.

Public source partitions and recorded proposal replay are NOT a reconstruction
of the platform's private stream or a real model call. Only a platform run can
establish platform performance. No mature checkpoints or forced late routes.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[k]='1'
import sys,json,hashlib,time
from pathlib import Path
from zipfile import ZipFile
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
label=sys.argv[1];seed=int(sys.argv[2]);planner=sys.argv[3] if len(sys.argv)>3 else 'recorded'
SRC=Path(os.environ.get('A_RESEARCH_SOURCE',str(ROOT/'artifacts'/('contest-abc-a-residual-v56' if label=='baseline' else 'contest-abc-a-path-v57'))))
OUT=ROOT/'output/a_path_v57_20261128'/f'{label}-{seed}-{planner}';OUT.mkdir()
sys.path[:0]=[str(SRC),str(SRC/'official-sdk')]
import contest_submission as app
from contest_harness.round import Round
sys.path.append(str(ROOT/'artifacts/contest-abc-a-path-v57'))
from test_trial_offline import Wire
from a_margin_guard import effective_count
initial=ROOT/'cpu-a-guide-20261110-v1';parent=initial
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(initial/'checkpoint.npz')=='fd1e08b2aad08b2e9754f9b2dfdc029481c0da7ecdedca0abb0ec6fcc818c757'
model=app.backend('A').load(parent/'checkpoint.npz')
initial_data={s:app.rows_data([json.loads(l) for l in (initial/'public'/f'{s}.jsonl').read_text().splitlines()],model) for s in ('train','validation')}
old_records=json.loads((ROOT/'output/v56-platform-diagnosis-20261128/v56-A-rounds.json').read_text())
class ReplayWire(Wire):
    def write(self,raw):
        frame=json.loads(raw)
        if frame['type']=='model_request':
            context=json.loads(frame['messages'][-1]['content']);eligible=context['continuation_policy']['eligible_routes']
            proposed=old_records[self.frame['round_index']-1]['proposed_family']
            if planner=='first':proposed=eligible[0] if eligible else 'retain_parent'
            self.family=proposed if proposed in context['plans'] else eligible[0] if eligible else 'retain_parent'
            (self.folder/'planning-context.json').write_text(json.dumps(context,indent=2))
        return super().write(raw)

def subset(data,mask):return dict(x=data['x'][mask],y=data['y'][mask])
def combine(items):return dict(x=np.concatenate([v['x'] for v in items]),y=np.concatenate([v['y'] for v in items]))
def rowhash(row):return hashlib.sha256(str(seed).encode()+row.astype('<f8').tobytes()).digest()
parts={}
with ZipFile(ROOT/'data/raw/gas/source.zip') as archive:
    for b in range(3,11):
        rows=archive.read(f'Dataset/batch{b}.dat').decode().splitlines()
        x=np.array([[float(v.split(':')[1]) for v in s.split()[1:]] for s in rows]);x[x==0]=0.
        d=dict(x=x,y=np.array([int(s.split()[0])-1 for s in rows]))
        bucket=np.array([int.from_bytes(rowhash(row)[:8],'big')/2**64 for row in x])
        parts[b]=[subset(d,mask) for mask in (bucket<.32,(bucket>=.32)&(bucket<.4),bucket>=.4)]
def data_for_round(i):
    if i<=2:return initial_data
    return {s:combine([initial_data[s]]+[parts[b][n] for b in range(3,i+1)]) for n,s in enumerate(('train','validation'))}
state=None;history=[];records=[];os.environ['CONTEST_WORK']=str(OUT/'workspace');start=time.monotonic()
protocol=dict(scope='Local ten-round actual SDK training; recorded or deterministic planner surrogate, public chronological data. NOT platform performance.',
    initial_checkpoint=str(initial/'checkpoint.npz'),initial_sha256=sha(initial/'checkpoint.npz'),seed=seed,planner=planner,
    source_hashes={str(p.relative_to(SRC)):sha(p) for p in SRC.rglob('*.py') if '__pycache__' not in p.parts},
    train_fraction=.32,validation_fraction=.08,holdout_fraction=.60,rounds=10)
(OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
for i in range(1,11):
    folder=OUT/str(i);folder.mkdir();data=data_for_round(i);train,validation=data['train'],data['validation']
    for s,ds in data.items():
        with (folder/f'{s}.jsonl').open('w') as f:
            for j,(x,y) in enumerate(zip(ds['x'],ds['y'])):
                f.write(json.dumps(dict(id=f'{s}-{j}',inputs=dict(features=x.tolist()),answer=model.meta['classes'][y]),separators=(',',':'))+'\n')
    digest=sha(parent/'checkpoint.npz')
    receipt=dict(artifact_id=f'offline-parent-{i}',artifact=dict(checkpoint_paths=['checkpoint.npz'],code_paths=[],predict_argv=['python3','/app/harness.py','predict']),files=[dict(path='checkpoint.npz',sha256=digest)])
    frame=dict(protocol='contest.harness.workspace.v2',prompt='Local full-path integration test; public data; not platform results.',
        prompt_version='industrial-workspace-flexible-v3',dataset_key='A',round_index=i,model_name=app.EXPECTED_MODEL,max_output_tokens=4096,
        parent_checkpoint_sha256=digest,parent_artifact=receipt,artifacts=[receipt],task_contract=dict(task='classification',
            public_projection=dict(train_path=str(folder/'train.jsonl'),validation_path=str(folder/'validation.jsonl'))),
        resource_limits=dict(artifact_upload_protocol='chunked-v1',artifact_bytes=512*1024**2,state_bytes=512*1024**2,
            candidate_upload_bytes_per_round=1024**3,state_upload_bytes_per_round=512*1024**2,upload_chunk_bytes=1024**2),
        state_path=str(state) if state else None,wall_seconds=660)
    wire=ReplayWire(frame,folder,history,'retain_parent',validation);rnd=Round.start(reader=wire,writer=wire);rnd.parent.root=parent
    tick=time.monotonic();app.train(rnd);elapsed=time.monotonic()-tick
    assert wire.record and rnd._finished and wire.calls==1
    if wire.record['selected_artifact_id']==f'offline-candidate-{i}':parent=wire.candidate
    state=wire.state;record=json.loads((state/'history-A.json').read_text())[-1]
    history.append(dict(id=f'offline-history-{i}',dataset_key='A',round_index=i,summary=record['decision']))
    model=app.backend('A').load(parent/'checkpoint.npz');assert effective_count(model)<100000
    assert (parent/'checkpoint.npz').stat().st_size<=16*1024**2
    row=dict(round=i,train_rows=len(train['y']),validation_rows=len(validation['y']),family=record['family'],
        proposed_family=record['proposed_family'],experiments=[dict(family=e['family'],accepted=e['accepted'],
            source_residual=bool(e['plan'].get('source_residual')),epochs=e['training']['epochs']) for e in record['experiments']],
        public_validation=app.measure('A',model,validation),method_execution=record.get('method_execution'),
        residual_steps=model.meta.get('a_source_residual',{}).get('steps',0),effective_parameters=effective_count(model),
        checkpoint=str(parent/'checkpoint.npz'),sha256=sha(parent/'checkpoint.npz'),seconds=elapsed,
        current_holdout=app.measure('A',model,parts[i][2]) if i>=3 else None,
        historical_holdouts={str(b):app.measure('A',model,parts[b][2]) for b in range(3,i+1)})
    records.append(row);(OUT/'report.json').write_text(json.dumps(dict(scope=protocol['scope'],complete=i==10,initial_sha256=protocol['initial_sha256'],rounds=records,seconds=time.monotonic()-start),indent=2))
    print(label,i,row['family'],row['experiments'],row['current_holdout'],'residual_steps',row['residual_steps'],flush=True)
print('TEN_ROUNDS_COMPLETE',label,flush=True)
