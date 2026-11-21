"""Real training + official SDK frames; simulated host/model explicitly marked offline."""
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'official-sdk'))
import contest_submission as app
from contest_harness.round import Round
from contest_harness.predict import Sample, normalize_output, serve_predictions
import contest_harness.predict as predict_module


def unpack(upload, folder):
    folder.mkdir()
    assert upload['finished']
    for item in upload['manifest']:
        content = upload['files'][item['path']]
        assert len(content) == item['size_bytes']
        assert 'sha256:' + hashlib.sha256(content).hexdigest() == item['sha256']
        path = folder/item['path']; path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(content)


class Wire:
    def __init__(self, frame, folder, history, family, validation, reply_mode='normal'):
        self.queue = [json.dumps(frame)+'\n']; self.frame=frame; self.folder=folder
        self.history=history; self.family=family; self.validation=validation
        self.record=None; self.state=None; self.candidate=None
        self.calls=0
        self.reply_mode=reply_mode
        self.uploads={}; self.chunks=0; self.sequence=0

    def readline(self):
        return self.queue.pop(0)

    def flush(self):
        pass

    def write(self, raw):
        f=json.loads(raw); kind=f['type']; reply={'id':f.get('id')}
        if kind != 'round_complete':
            assert f['id'] == self.sequence
            self.sequence += 1
        if kind=='history_request':
            reply.update(type='history_response',records=self.history)
        elif kind=='model_request':
            self.calls+=1
            context=json.loads(f['messages'][-1]['content'])
            assert context['dataset']==self.frame['dataset_key']
            if self.calls == 1:
                assert len(context['previous_experiments'])==min(3,self.frame['round_index']-1)
            assert f['enable_thinking'] is False
            assert f['max_tokens'] <= self.frame['max_output_tokens']
            truncated = self.reply_mode == 'always_truncated' or (self.reply_mode == 'truncated_then_valid' and self.calls == 1)
            message = {'content':None, 'reasoning_content':'Unfinished reasoning without a final answer.'} if truncated else {
                'content':json.dumps({'family':self.family,'reason':'Offline test route; real CPU training, simulated model receipt.'})}
            reply.update(type='model_response',call_id='offline-call-'+str(self.frame['round_index'])+'-'+str(self.calls),response={
                'choices':[{'finish_reason':'length' if truncated else 'stop','message':message}],
                'usage':{'prompt_tokens':100,'completion_tokens':f['max_tokens'] if truncated else 32}})
        elif kind=='upload_begin_request':
            assert f['kind'] in ('candidate','state')
            assert all('data_base64' not in item for item in f['files'])
            upload_id='offline-upload-'+str(len(self.uploads))
            self.uploads[upload_id]=dict(kind=f['kind'],manifest=f['files'],
                files={item['path']:bytearray() for item in f['files']},finished=False)
            reply.update(type='upload_begin_response',upload_id=upload_id)
        elif kind=='upload_chunk_request':
            upload=self.uploads[f['upload_id']]; assert not upload['finished']
            data=upload['files'][f['path']]; assert f['offset']==len(data)
            chunk=base64.b64decode(f['data_base64'],validate=True)
            assert 0 < len(chunk) <= self.frame['resource_limits']['upload_chunk_bytes']
            data.extend(chunk); self.chunks+=1
            reply.update(type='upload_chunk_response',offset=len(data))
        elif kind=='upload_finish_request':
            upload=self.uploads[f['upload_id']]
            for item in upload['manifest']:
                data=upload['files'][item['path']]
                assert len(data)==item['size_bytes']
                assert 'sha256:'+hashlib.sha256(data).hexdigest()==item['sha256']
            upload['finished']=True
            reply.update(type='upload_finish_response',upload_id=f['upload_id'])
        elif kind=='candidate_request':
            assert 'files' not in f
            upload=self.uploads[f['upload_id']]; assert upload['kind']=='candidate'
            self.candidate=self.folder/'candidate';unpack(upload,self.candidate)
            model=app.backend(self.frame['dataset_key']).load(self.candidate/'checkpoint.npz')
            values=app.measure(self.frame['dataset_key'],model,self.validation)
            # Minimum SDK receipt: do not invent optional validation fields.
            assert values
            reply.update(type='candidate_response',artifact_id='offline-candidate-'+str(self.frame['round_index']))
        elif kind=='state_request':
            assert 'files' not in f
            upload=self.uploads[f['upload_id']]; assert upload['kind']=='state'
            self.state=self.folder/'saved-state';unpack(upload,self.state)
            reply.update(type='state_response',state_sha256='sha256:'+'11'*32)
        elif kind=='round_complete':
            self.record=f['record'];reply={'type':'round_ack','accepted':True}
        else:
            raise AssertionError(kind)
        self.queue.append(json.dumps(reply)+'\n')


def run(data_root):
    packages={'A':'cpu-a-guide-20261110-v1','B':'cpu-b-rul-20261110-v1','C':'cpu-c-guide-20261110-v1'}
    routes={'A':['capacity64','clean_polish','balanced_continuation'],
            'B':['log_physics','clean_polish','late_penalty'],
            'C':['condition_capacity','clean_polish','late_penalty']}
    report={'scope':'OFFLINE simulated host/Qwen; real public-data training, not platform results',
            'sdk_version':'1.0.4', 'upload_protocol':'chunked-v1', 'datasets':{}}
    with tempfile.TemporaryDirectory() as tmp:
        temp=Path(tmp); os.environ['CONTEST_WORK']=str(temp/'workspace')
        for key, package in packages.items():
            source=data_root/package
            model=app.backend(key).load(source/'checkpoint.npz')
            rows=[json.loads(x) for x in (source/'public/validation.jsonl').read_text().splitlines() if x]
            validation=app.rows_data(rows,model)
            parent=source; state=None; history=[]; rounds=[]
            for i,family in enumerate(routes[key],1):
                folder=temp/(key+str(i));folder.mkdir()
                sha=hashlib.sha256((parent/'checkpoint.npz').read_bytes()).hexdigest()
                model=app.backend(key).load(parent/'checkpoint.npz')
                baseline=app.measure(key,model,validation)
                receipt={'artifact_id':'offline-parent-'+str(i),'artifact':{'checkpoint_paths':['checkpoint.npz'],'code_paths':[],
                         'predict_argv':['python3','/app/harness.py','predict']},
                         'files':[{'path':'checkpoint.npz','sha256':sha}]}
                frame=dict(protocol='contest.harness.workspace.v2',prompt='Offline test prompt',prompt_version='industrial-workspace-flexible-v3',
                           dataset_key=key,round_index=i,model_name=app.EXPECTED_MODEL,max_output_tokens=1024,
                           parent_checkpoint_sha256=sha,parent_artifact=receipt,artifacts=[receipt],
                           task_contract={'task':model.meta['task'],'public_projection':{'train_path':str(source/'public/train.jsonl'),
                           'validation_path':str(source/'public/validation.jsonl')}},
                           resource_limits={'artifact_upload_protocol':'chunked-v1','artifact_bytes':512*1024*1024,
                           'state_bytes':512*1024*1024,'candidate_upload_bytes_per_round':1024*1024*1024,
                           'state_upload_bytes_per_round':512*1024*1024,'upload_chunk_bytes':4096},
                           state_path=str(state) if state else None,wall_seconds=660)
                assert 'current_validation' not in frame
                wire=Wire(frame,folder,history,family,validation)
                rnd=Round.start(reader=wire,writer=wire);rnd.parent.root=parent
                app.train(rnd)
                assert wire.calls==1 and wire.record and rnd._finished
                assert wire.chunks>0 and wire.uploads and all(x['finished'] for x in wire.uploads.values())
                assert wire.record['history_ids']==[x['id'] for x in history]
                if wire.record['selected_artifact_id']!=receipt['artifact_id']:parent=wire.candidate
                state=wire.state
                local=json.loads((state/('history-'+key+'.json')).read_text())
                assert len(local)==i and local[-1]['training']['epochs']>0
                expected='offline-candidate-'+str(i) if local[-1]['training']['best_epoch'] else receipt['artifact_id']
                assert wire.record['selected_artifact_id']==expected
                rounds.append(dict(local[-1], verified_uploads=len(wire.uploads), verified_chunks=wire.chunks))
                history.append({'id':'offline-history-'+str(i),'record':wire.record})
            os.environ['CONTEST_DATASET_KEY']=key
            sample=Sample(model.meta['task'],rows[0]['inputs'])
            normalize_output(sample.task,app.predict(sample,parent))
            # Make the reader demand a flushed prediction before exposing line two.
            class Writer(io.StringIO):
                flushes=0
                def flush(self):self.flushes+=1
            writer=Writer(); line=json.dumps({'task':sample.task,'inputs':sample.inputs})+'\n'
            class Reader:
                def __iter__(self):
                    yield line
                    assert writer.flushes==1 and writer.getvalue().count('\n')==1
                    yield line
            saved=predict_module.model_dir;predict_module.model_dir=lambda:parent
            try:serve_predictions(app.predict,reader=Reader(),writer=writer)
            finally:predict_module.model_dir=saved
            assert writer.flushes==2
            report['datasets'][key]={'rounds':rounds,'streaming_flush':True,'missing_host_metrics_supported':True,
                'chunked_candidate_and_state_uploads_verified':True,
                'selected':app.measure(key,app.backend(key).load(parent/'checkpoint.npz'),validation)}
            print(json.dumps({'dataset':key,'three_rounds':'passed','streaming_flush':True}),flush=True)
    # Exact-tie regression: IO must not alter even one floating-point score.
    from unittest.mock import patch
    from types import SimpleNamespace
    import numpy as np
    raw=np.array([[.5,.5]])
    paths,_=app.flatten({'x':1.})
    fake=SimpleNamespace(meta={'paths':paths,'task':'classification','classes':['a','b']},predict=lambda x:raw)
    with patch.object(app,'cached_model',return_value=fake):
        output=app.predict(SimpleNamespace(dataset_key='A',task='classification',inputs={'x':1.}),Path('/tmp'))
    assert [r['score'] for r in output]==[.5,.5]
    report['classification_scores_unchanged_on_ties']=True
    (ROOT/'verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':
    run(Path(sys.argv[1]))
