"""Offline validation of the immutable submitted image; never contacts a service.

The container runs the actual production harness entry and production training
plans. Only the host and model responses are simulated. Test data is public.
"""
import argparse
import ast
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import selectors
import subprocess
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / 'artifacts/contest-abc-historical-v13'
OUT = Path(__file__).resolve().parent
sys.path[:0] = [str(PKG), str(PKG/'official-sdk')]
import numpy as np
import contest_submission as app
from test_trial_offline import Wire

DOCKER = '/Applications/Docker.app/Contents/Resources/bin/docker'
IMAGE = 'ptr-harness:research-abc-v13-sdk104'
PACKAGES = {'A':'cpu-a-guide-20261110-v1', 'B':'cpu-b-rul-20261110-v1',
            'C':'cpu-c-guide-20261110-v1'}
BASE = [DOCKER, 'run', '--rm', '--platform', 'linux/amd64', '--network', 'none',
        '--read-only', '--cpus', '2', '--memory', '4g', '--pids-limit', '128',
        '--tmpfs', '/tmp:rw,size=128m', '--tmpfs', '/workspace:rw,size=512m',
        '-e', 'PYTHONPATH=', '-e', 'PYTHONDONTWRITEBYTECODE=1']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')


def log(value):
    print(json.dumps(value, ensure_ascii=False), flush=True)


def rows(key, split):
    with (ROOT/PACKAGES[key]/'public'/(split+'.jsonl')).open() as h:
        return [json.loads(x) for x in h if x.strip()]


def spaced(data, maximum):
    if len(data) <= maximum:
        return data
    return [data[i] for i in np.linspace(0, len(data)-1, maximum, dtype=int)]


def mounts(folder, target):
    return ['--mount', f'type=bind,source={folder},target={target},readonly']


def descriptor(folder):
    names=sorted(str(p.relative_to(folder)) for p in folder.rglob('*')
                 if p.is_file() and '__pycache__' not in p.parts)
    assert 'checkpoint.npz' in names and 'harness.py' in names
    assert 1 < len(names) <= 64
    return dict(checkpoint_paths=['checkpoint.npz'],
                code_paths=[n for n in names if n != 'checkpoint.npz'],
                predict_argv=['python3','/app/harness.py','predict'])


def predictor_command(folder, key, desc, use_context=True):
    task='classification' if key == 'A' else 'regression'
    command=BASE+['-i','--workdir','/tmp']+mounts(folder,'/app')+mounts(folder,'/model')
    if use_context:
        context=dict(protocol='contest.predict-context.v1',dataset_key=key,task=task,
                     artifact=desc,artifact_id='offline-isolated-'+key)
        command+=['-e','CONTEST_PREDICTION_CONTEXT='+json.dumps(context,separators=(',',':'))]
    else:
        command+=['-e','CONTEST_DATASET_KEY='+key,'-e','CONTEST_TASK='+task]
    # Intentionally omit CONTEST_ARTIFACT_PATH: test the official /model default.
    return command+['--entrypoint',desc['predict_argv'][0],IMAGE]+desc['predict_argv'][1:]


def predict_stream(folder,key,data,label,desc=None,order_test=False):
    desc=desc or descriptor(folder)
    model=app.backend(key).load(folder/'checkpoint.npz')
    before={str(p.relative_to(folder)):sha(p) for p in folder.rglob('*') if p.is_file()}
    task=model.meta['task']; maximum=0.; count=0
    error_path=OUT/(label+'-stderr.log')
    with error_path.open('w+') as error:
        process=subprocess.Popen(predictor_command(folder,key,desc),stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,stderr=error,text=True,bufsize=1)
        try:
            with selectors.DefaultSelector() as ready:
                ready.register(process.stdout,selectors.EVENT_READ)
                def send(row):
                    nonlocal maximum,count
                    process.stdin.write(json.dumps({'task':task,'inputs':row['inputs']},ensure_ascii=False)+'\n')
                    process.stdin.flush()
                    assert ready.select(90), 'No flushed prediction: '+label
                    line=process.stdout.readline()
                    assert line, 'Premature prediction exit: '+label
                    response=json.loads(line); assert set(response)=={'outputs'}
                    actual=response['outputs']
                    paths,x=app.flatten(row['inputs']); assert paths==model.meta.get('raw_paths',model.meta['paths'])
                    expected=model.predict(np.asarray([x],dtype=np.float64))[0]
                    if key=='A':
                        assert [x['label'] for x in actual]==model.meta['classes']
                        values=[x['score'] for x in actual]
                        assert sum(v==max(values) for v in values)==1
                        assert all(math.isfinite(v) and 0 <= v <= 1 for v in values)
                        pairs=zip(values,expected)
                    else:
                        assert set(actual)=={'value'} and math.isfinite(actual['value']) and actual['value']>=0
                        pairs=[(actual['value'],expected)]
                    for a,b in pairs:
                        maximum=max(maximum,abs(a-b))
                        assert math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-10),(label,a,b)
                    count+=1
                    return response
                for row in data:
                    send(row)
                if order_test:
                    original=data[0]
                    first=send(original)
                    for row in reversed(spaced(data,23)):
                        send(row)
                    def reverse_keys(x):
                        if isinstance(x,dict):return {k:reverse_keys(x[k]) for k in reversed(list(x))}
                        if isinstance(x,list):return [reverse_keys(z) for z in x]
                        return x
                    shuffled=dict(original,inputs=reverse_keys(original['inputs']))
                    assert send(shuffled)==first
                    assert send(original)==first
            process.stdin.close()
            assert process.wait(timeout=30)==0
            assert not process.stdout.read(), 'Extra stdout outside protocol'
        finally:
            if process.poll() is None: process.kill();process.wait()
            process.stdout.close()
            if not process.stdin.closed: process.stdin.close()
    assert before=={str(p.relative_to(folder)):sha(p) for p in folder.rglob('*') if p.is_file()}
    result=dict(passed=True,rows=count,max_difference=maximum,input_order_and_repeat_test=order_test,
                full_app_hidden=True,declared_files_only=True,context_only_dataset_selection=True,
                artifact_path_default=True,read_only=True,network='none')
    log({'prediction':label,**result})
    return result


def phase_predictions():
    results={}
    existing=ROOT/'output/platform_artifactfix_v6_20261119/isolated-candidates'
    for key in PACKAGES:
        data=rows(key,'validation')
        for candidate in sorted(existing.glob(key+'-*/host-declared-files')):
            label=candidate.parent.name
            chosen=data if label.endswith('clean_polish') else spaced(data,128)
            results[label]=predict_stream(candidate,key,chosen,label,order_test=True)
            write(OUT/'prediction-progress.json',results)
    assert len(results)==10
    result=dict(passed=True,routes=results,total_prediction_requests=sum(r['rows'] for r in results.values()),
                all_public_validation_rows={k:len(rows(k,'validation')) for k in PACKAGES},
                paid_model_calls=0,platform_trial_launches=0)
    write(OUT/'phase1-predictions.json',result)
    return result


class Host(Wire):
    def __init__(self,*args,mode='normal',**kwargs):
        super().__init__(*args,reply_mode='normal',**kwargs)
        self.mode=mode;self.declaration=None;self.requests=[];self.event_counts={}
    def write(self,raw):
        frame=json.loads(raw);kind=frame['type']
        self.event_counts[kind]=self.event_counts.get(kind,0)+1
        if kind=='candidate_request':
            self.declaration=frame['artifact']
            upload=self.uploads[frame['upload_id']]
            declared=self.declaration['checkpoint_paths']+self.declaration['code_paths']
            assert sorted(declared)==sorted(upload['files']) and len(declared)<=64
        super().write(raw)
        if kind=='model_request':
            self.requests.append(frame)
            if (self.calls==1 and self.mode!='normal') or self.mode.startswith('always_'):
                response=json.loads(self.queue[-1])
                choice=response['response']['choices'][0]
                if self.mode in ('truncated_then_valid','always_truncated'):
                    choice.update(finish_reason='length',message={'content':None,'reasoning_content':'No final answer.'})
                elif self.mode in ('malformed_then_valid','always_malformed'):
                    choice.update(finish_reason='stop',message={'content':'{"family":'})
                elif self.mode in ('empty_then_valid','always_empty'):
                    choice.update(finish_reason='stop',message={'content':'  '})
                elif self.mode=='always_bad_family':
                    choice.update(finish_reason='stop',message={'content':'{"family":"undeclared","reason":"bad"}'})
                elif self.mode=='always_tool_call':
                    choice.update(finish_reason='tool_calls',message={'content':None,'tool_calls':[{}]})
                elif self.mode=='always_rpc_mismatch':
                    response['id']=-100
                else:raise AssertionError(self.mode)
                self.queue[-1]=json.dumps(response)+'\n'


def start_frame(key,round_index,parent,desc,data,state=None,output_limit=4096):
    names=desc['checkpoint_paths']+desc['code_paths']
    receipt=dict(artifact_id='offline-parent-'+key+'-'+str(round_index),artifact=desc,
                 files=[{'path':n,'sha256':sha(parent/n)} for n in names])
    return dict(protocol='contest.harness.workspace.v2',prompt='Offline simulated host only.',
        prompt_version='industrial-workspace-flexible-v3',dataset_key=key,round_index=round_index,
        model_name=app.EXPECTED_MODEL,max_output_tokens=output_limit,
        parent_checkpoint_sha256=sha(parent/'checkpoint.npz'),parent_artifact=receipt,artifacts=[receipt],
        task_contract={'task':'classification' if key=='A' else 'regression',
                       'public_projection':{'train_path':'/data/train.jsonl','validation_path':'/data/validation.jsonl'}},
        resource_limits={'artifact_upload_protocol':'chunked-v1','artifact_bytes':512*1024*1024,
                         'state_bytes':512*1024*1024,'candidate_upload_bytes_per_round':1024*1024*1024,
                         'state_upload_bytes_per_round':512*1024*1024,'upload_chunk_bytes':16384},
        state_path='/state' if state else None,wall_seconds=180)


def run_cli(frame,folder,history,family,validation,parent,data,state=None,mode='normal',expected_failure=None):
    wire=Host(frame,folder,history,family,validation,mode=mode)
    command=BASE+['-i']+mounts(parent,'/previous')+mounts(data,'/data')
    if state:command+=mounts(state,'/state')
    command+=[IMAGE,'train']
    events=[];failed=None
    with (folder/'stderr.log').open('w+') as error:
        process=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=error,text=True,bufsize=1)
        started=time.monotonic()
        try:
            process.stdin.write(wire.readline());process.stdin.flush()
            with selectors.DefaultSelector() as ready:
                ready.register(process.stdout,selectors.EVENT_READ)
                while True:
                    assert ready.select(210),'Training CLI stopped responding'
                    line=process.stdout.readline()
                    if not line:break
                    event=json.loads(line);events.append(event['type'])
                    if event['type']=='round_failed':failed=event;break
                    wire.write(line)
                    process.stdin.write(wire.readline());process.stdin.flush()
                    if event['type']=='round_complete':break
            process.stdin.close();code=process.wait(timeout=30)
            remainder=process.stdout.read();assert not remainder,(code,remainder)
        finally:
            if process.poll() is None:process.kill();process.wait()
            process.stdout.close()
            if not process.stdin.closed:process.stdin.close()
    write(folder/'transport-summary.json',dict(exit_code=code,events=wire.event_counts,
        model_calls=wire.calls,elapsed_seconds=time.monotonic()-started,failure=failed))
    if expected_failure:
        assert code==1 and failed=={'type':'round_failed','error':expected_failure},(code,failed)
        assert wire.record is None and not wire.uploads
    else:
        assert code==0 and wire.record and failed is None,(code,failed,str(folder/'stderr.log'))
    return wire


def phase_chain():
    report={}
    chain_root=OUT/'multi-round';chain_root.mkdir(exist_ok=True)
    for key in PACKAGES:
        task=chain_root/key;task.mkdir(exist_ok=True)
        data=task/'data';data.mkdir(exist_ok=True)
        training=spaced(rows(key,'train'),2048);valid=spaced(rows(key,'validation'),512)
        for split,samples in [('train',training),('validation',valid)]:
            (data/(split+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in samples))
        parent=ROOT/PACKAGES[key]
        desc=dict(checkpoint_paths=['checkpoint.npz'],code_paths=[],predict_argv=['python3','/app/harness.py','predict'])
        state=None;history=[];rounds=[]
        families={'A':['balanced_continuation','capacity64','clean_polish','retain_parent'],
                  'B':['clean_polish','log_physics','late_penalty','retain_parent'],
                  'C':['clean_polish','condition_capacity','late_penalty','retain_parent']}[key]
        modes=['normal','truncated_then_valid','malformed_then_valid','empty_then_valid']
        for index,(family,mode) in enumerate(zip(families,modes),1):
            folder=task/('round-'+str(index));folder.mkdir()
            base_model=app.backend(key).load(parent/'checkpoint.npz')
            validation=app.rows_data(valid,base_model)
            before=sha(parent/'checkpoint.npz')
            state_before={str(p.relative_to(state)):sha(p) for p in state.rglob('*') if p.is_file()} if state else None
            if family=='capacity64' and base_model.meta['hidden']>=64:family='dropout_continuation'
            frame=start_frame(key,index,parent,desc,data,state,output_limit=1024 if index==2 else 4096)
            wire=run_cli(frame,folder,history,family,validation,parent,data,state,mode)
            assert before==sha(parent/'checkpoint.npz')
            if state:assert state_before=={str(p.relative_to(state)):sha(p) for p in state.rglob('*') if p.is_file()}
            expected_calls=1 if mode=='normal' else 2
            assert wire.calls==expected_calls
            assert wire.record['model_call_ids']==['offline-call-'+str(index)+'-'+str(i) for i in range(1,expected_calls+1)]
            assert wire.record['history_ids']==[x['id'] for x in history]
            local=json.loads((wire.state/('history-'+key+'.json')).read_text())
            assert len(local)==index
            record=local[-1];trained=record['training']
            assert record['parent_sha256']==before
            assert record['proposed_family']==family
            assert record['family']==family or (key in ('A','B') and record['policy_reason'] in ('premature_retain_replaced_by_probe','already_measured_route_replaced_by_probe'))
            assert len(record['model_attempts'])==expected_calls
            if record['family']=='retain_parent':
                assert trained is None and wire.candidate is None
            else:
                assert trained['epochs']>0 and trained['migration_max_delta']<=1e-12 and trained['optimizer_preserved']
                # This is the final production image, with original 64-epoch plans.
                original_context=json.loads(wire.requests[0]['messages'][-1]['content'])
                assert all(p['max_epochs']==64 for p in original_context['plans'].values())
            if wire.candidate:
                assert wire.record['selected_artifact_id']=='offline-candidate-'+str(index)
                new_model=app.backend(key).load(wire.candidate/'checkpoint.npz')
                assert new_model.meta['steps']>base_model.meta['steps']
                assert app.improves(key,app.measure(key,new_model,validation),app.measure(key,base_model,validation))
                prediction=predict_stream(wire.candidate,key,spaced(valid,64),key+'-round-'+str(index),wire.declaration)
                parent=wire.candidate;desc=wire.declaration
            else:
                assert wire.record['selected_artifact_id']==frame['parent_artifact']['artifact_id']
                prediction=None
            assert all(x['finished'] for x in wire.uploads.values())
            state=wire.state
            history.append({'id':'offline-history-'+str(index),'record':wire.record})
            entry=dict(round=index,family=family,reply_scenario=mode,model_calls=wire.calls,
                       paid_calls=0,training=trained,selected_checkpoint_sha256=sha(parent/'checkpoint.npz'),
                       candidate_promoted=wire.candidate is not None,isolated_prediction=prediction,
                       state_files=len([p for p in state.rglob('*') if p.is_file()]),state_preserved=True,
                       chunked_uploads=len(wire.uploads),original_production_entry=True)
            rounds.append(entry);log({'chain':key,'round':index,'passed':True,'promoted':entry['candidate_promoted'],
                                    'epochs':None if trained is None else trained['epochs']})
            report[key]=dict(training_rows=len(training),validation_rows=len(valid),rounds=rounds)
            write(OUT/'chain-progress.json',report)
    result=dict(passed=True,datasets=report,actual_image_entry='python3 /app/harness.py train',
                algorithm_or_epoch_limits_patched=False,host_and_model_simulated=True,network='none',
                paid_model_calls=0,platform_trial_launches=0)
    write(OUT/'phase2-chain.json',result)
    return result


def phase_faults():
    work=OUT/'faults';work.mkdir(exist_ok=True)
    data=work/'data';data.mkdir(exist_ok=True)
    samples={s:spaced(rows('A',s),64) for s in ('train','validation')}
    for split,sample in samples.items():
        (data/(split+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in sample))
    parent=ROOT/PACKAGES['A'];parent_hash=sha(parent/'checkpoint.npz')
    desc=dict(checkpoint_paths=['checkpoint.npz'],code_paths=[],predict_argv=['python3','/app/harness.py','predict'])
    validation=app.rows_data(samples['validation'],app.backend('A').load(parent/'checkpoint.npz'))
    failures={}
    cases=[('always_truncated','MODEL_REPLY_TRUNCATED',2),('always_empty','MODEL_REPLY_EMPTY',2),
           ('always_malformed','MODEL_REPLY_JSON',2),('always_bad_family','MODEL_REPLY_SCHEMA',2),
           ('always_tool_call','MODEL_REPLY_FINISH',2),('always_rpc_mismatch','RPC_MISMATCH',1),
           ('bad_parent_digest','PARENT_DIGEST_MISMATCH',0),('bad_model_binding','PARTICIPANT_EXCEPTION',0),
           ('round11','PARTICIPANT_EXCEPTION',0)]
    for name,error,calls in cases:
        folder=work/name;folder.mkdir()
        frame=start_frame('A',1,parent,desc,data)
        mode=name if name.startswith('always_') else 'normal'
        if name=='bad_parent_digest':
            frame['parent_checkpoint_sha256']='00'*32
            frame['parent_artifact']['files'][0]['sha256']='00'*32
        elif name=='bad_model_binding':frame['model_name']='offline-wrong-model'
        elif name=='round11':frame['round_index']=11
        wire=run_cli(frame,folder,[],'clean_polish',validation,parent,data,mode=mode,expected_failure=error)
        assert wire.calls==calls and sha(parent/'checkpoint.npz')==parent_hash
        failures[name]=dict(passed=True,error=error,simulated_model_calls=calls,training_or_artifact_upload=False,
                            protocol_error_frame=True)
        log({'fault':name,'passed':True,'error':error,'calls':calls})
    # The selected-artifact prediction entry must reject invalid inputs cleanly.
    prediction_failures={}
    existing=ROOT/'output/platform_artifactfix_v6_20261119/isolated-candidates'
    for key in PACKAGES:
        artifact=work/('predict-'+key)
        app.package_candidate(key,ROOT/PACKAGES[key]/'checkpoint.npz',artifact)
        sample=rows(key,'validation')[0];task='classification' if key=='A' else 'regression'
        cases={'empty_inputs':{'task':task,'inputs':{}},
               'target_derived_inputs':{'task':task,'inputs':{'rul':1}},
               'boolean_inputs':{'task':task,'inputs':{'x':True}},
               'nonfinite_inputs':{'task':task,'inputs':{'x':float('nan')}},
               'task_mismatch':{'task':'regression' if key=='A' else 'classification','inputs':sample['inputs']}}
        for name,request in cases.items():
            completed=subprocess.run(predictor_command(artifact,key,descriptor(artifact)),
                input=json.dumps(request)+'\n',text=True,capture_output=True,timeout=90)
            assert completed.returncode==1 and not completed.stdout,(key,name,completed.stdout)
            assert 'Traceback' in completed.stderr and 'ModuleNotFoundError' not in completed.stderr
            prediction_failures[key+'-'+name]=dict(passed=True,returncode=1,no_invalid_prediction_emitted=True)
    # Repeat the official baseline flatten equivalence over the whole schema,
    # with shuffled dictionary insertion order and fixed metadata invariants.
    def function_ast(path):
        tree=ast.parse(path.read_text())
        return ast.dump(next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='flatten'),include_attributes=False)
    for key in PACKAGES:
        assert function_ast(PKG/'input_schema.py')==function_ast(ROOT/PACKAGES[key]/'baselines/data.py')
    result=dict(passed=True,training_failure_cases=failures,prediction_failure_cases=prediction_failures,
                official_input_flatten_ast_unchanged_for_all_tasks=True,
                original_production_cli=True,network='none',paid_model_calls=0,platform_trial_launches=0)
    write(OUT/'phase3-faults.json',result)
    log({'fault_suite':'passed','training_cases':len(failures),'prediction_cases':len(prediction_failures)})
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['predictions','chain','faults'])
    args=parser.parse_args()
    if args.phase=='predictions':phase_predictions()
    elif args.phase=='chain':phase_chain()
    else:phase_faults()


if __name__=='__main__':main()
