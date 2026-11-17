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


def unpack(items, folder):
    folder.mkdir()
    for item in items:
        path = folder/item['path']; path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(base64.b64decode(item['data_base64']))


class Wire:
    def __init__(self, frame, folder, history, family, validation, reject=False):
        self.queue = [json.dumps(frame)+'\n']; self.frame=frame; self.folder=folder
        self.history=history; self.family=family; self.validation=validation
        self.record=None; self.state=None; self.candidate=None; self.reject=reject
        self.calls=0

    def readline(self):
        return self.queue.pop(0)

    def flush(self):
        pass

    def write(self, raw):
        f=json.loads(raw); kind=f['type']; reply={'id':f.get('id')}
        if kind=='history_request':
            reply.update(type='history_response',records=self.history)
        elif kind=='model_request':
            self.calls+=1
            context=json.loads(f['messages'][-1]['content'])
            assert context['dataset']==self.frame['dataset_key']
            assert len(context['previous_experiments'])==self.frame['round_index']-1
            reply.update(type='model_response',call_id='offline-call-'+str(self.frame['round_index']),response={
                'choices':[{'message':{'content':json.dumps({'family':self.family,'reason':'Offline test route; real CPU training, simulated model receipt.'})}}]})
        elif kind=='candidate_request':
            self.candidate=self.folder/'candidate';unpack(f['files'],self.candidate)
            model=app.backend(self.frame['dataset_key']).load(self.candidate/'checkpoint.npz')
            values=app.measure(self.frame['dataset_key'],model,self.validation)
            if self.reject: values=self.frame['current_validation']['metrics']
            reply.update(type='candidate_response',artifact_id='offline-candidate-'+str(self.frame['round_index']),summary={'metrics':values})
        elif kind=='state_request':
            self.state=self.folder/'saved-state';unpack(f['files'],self.state)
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
    report={'scope':'OFFLINE simulated host/Qwen; real public-data training, not platform results', 'datasets':{}}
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
                           current_validation={'metrics':baseline},state_path=str(state) if state else None,wall_seconds=660)
                wire=Wire(frame,folder,history,family,validation,reject=i==2)
                rnd=Round.start(reader=wire,writer=wire);rnd.parent.root=parent
                app.train(rnd)
                assert wire.calls==1 and wire.record and rnd._finished
                assert wire.record['history_ids']==[x['id'] for x in history]
                if i==2: assert wire.record['selected_artifact_id']==receipt['artifact_id']
                if wire.record['selected_artifact_id']!=receipt['artifact_id']:parent=wire.candidate
                state=wire.state
                local=json.loads((state/('history-'+key+'.json')).read_text())
                assert len(local)==i and local[-1]['training']['epochs']>0
                rounds.append(local[-1])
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
            report['datasets'][key]={'rounds':rounds,'streaming_flush':True,'selected':app.measure(key,app.backend(key).load(parent/'checkpoint.npz'),validation)}
            print(json.dumps({'dataset':key,'three_rounds':'passed','streaming_flush':True}),flush=True)
    (ROOT/'verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':
    run(Path(sys.argv[1]))
