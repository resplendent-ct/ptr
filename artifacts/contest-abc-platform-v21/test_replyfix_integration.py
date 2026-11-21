"""Real SDK frames and real small CPU updates; host/model are explicitly simulated."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

from test_trial_offline import Wire, Round, app
from contest_harness.errors import HarnessError


def run(data_root):
    report = {'scope':'OFFLINE: simulated model/host; real SDK, parent checkpoints and CPU training', 'datasets':{}}
    packages = {'A':'cpu-a-guide-20261110-v1','B':'cpu-b-rul-20261110-v1','C':'cpu-c-guide-20261110-v1'}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp); os.environ['CONTEST_WORK']=str(root/'work')
        for key, package in packages.items():
            source = data_root/package; model = app.backend(key).load(source/'checkpoint.npz')
            data = root/key; data.mkdir()
            for split, count in [('train',256),('validation',128)]:
                rows=[]
                with (source/'public'/(split+'.jsonl')).open() as handle:
                    for line in handle:
                        if line.strip(): rows.append(json.loads(line))
                        if len(rows)==count: break
                (data/(split+'.jsonl')).write_text(''.join(json.dumps(row)+'\n' for row in rows))
            validation=app.rows_data(rows,model)
            sha=hashlib.sha256((source/'checkpoint.npz').read_bytes()).hexdigest()
            parent={'artifact_id':'offline-parent','artifact':{'checkpoint_paths':['checkpoint.npz'],'code_paths':[],
                    'predict_argv':['python3','/app/harness.py','predict']},'files':[{'path':'checkpoint.npz','sha256':sha}]}
            frame=dict(protocol='contest.harness.workspace.v2',prompt='Offline integration',prompt_version='industrial-workspace-flexible-v3',
                dataset_key=key,round_index=1,model_name=app.EXPECTED_MODEL,max_output_tokens=8192,
                parent_checkpoint_sha256=sha,parent_artifact=parent,artifacts=[parent],
                task_contract={'task':model.meta['task'],'public_projection':{
                    'train_path':str(data/'train.jsonl'),'validation_path':str(data/'validation.jsonl')}},
                resource_limits={'artifact_upload_protocol':'chunked-v1','artifact_bytes':512*1024*1024,
                    'state_bytes':512*1024*1024,'candidate_upload_bytes_per_round':1024*1024*1024,
                    'state_upload_bytes_per_round':512*1024*1024,'upload_chunk_bytes':4096},wall_seconds=660)
            original=app.plans_for
            def small_plans(k,m,training=None):
                return {name:dict(plan,max_epochs=2) for name,plan in original(k,m,training).items()}
            folder=data/'success';folder.mkdir()
            wire=Wire(frame,folder,[],'clean_polish',validation,reply_mode='truncated_then_valid')
            rnd=Round.start(reader=wire,writer=wire);rnd.parent.root=source
            with patch.object(app,'plans_for',small_plans): app.train(rnd)
            assert rnd._finished and wire.calls==2
            assert wire.record['model_call_ids']==rnd.call_ids
            saved=json.loads((wire.state/('history-'+key+'.json')).read_text())[0]
            assert saved['training']['epochs']==2 and saved['training']['optimizer_preserved']
            assert saved['model_attempts'][0]['error']=='MODEL_REPLY_TRUNCATED'
            assert saved['model_attempts'][1]['status']=='accepted'
            assert (wire.state/(key+'-round-1-model-receipts.json')).exists()
            if wire.candidate: assert (wire.candidate/'model_decisions.py').is_file()
            folder=data/'failure';folder.mkdir()
            bad=Wire(frame,folder,[],'clean_polish',validation,reply_mode='always_truncated')
            rnd=Round.start(reader=bad,writer=bad);rnd.parent.root=source
            with patch.object(app,'execute',side_effect=AssertionError('Training after invalid response')):
                try: app.train(rnd)
                except HarnessError as exc: assert exc.code=='MODEL_REPLY_TRUNCATED'
                else: raise AssertionError('Expected bounded structured failure')
            assert bad.calls==2 and not bad.record and not bad.uploads
            report['datasets'][key]=dict(recovered_after_truncation=True,successful_model_calls=2,
                genuine_receipt_ids_preserved=True,real_training_epochs=2,state_uploaded=True,
                candidate_uploaded=wire.candidate is not None,two_invalid_replies_stop_before_training=True)
    (Path(__file__).parent/'verification-replyfix-integration.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__': run(Path(sys.argv[1]).resolve())
