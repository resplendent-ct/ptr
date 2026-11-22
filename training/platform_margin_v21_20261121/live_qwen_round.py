"""One actual PyTRIO sampling request reached through Harness rnd.model().

The local SDK host is a protocol adapter, not the competition service. Its call
correlation ID is explicitly local; the raw real sampling response is retained.
No second paid request or fallback model is permitted.
"""
from replay import *
import subprocess,importlib.util
from datetime import datetime,timezone
OUT=OUT/'live-qwen-round';TOKENIZER=ROOT/'training/qwen_lora_20261118/model-cache/models/Qwen--Qwen3.8-27B/snapshots/master'
BASE=ROOT/'output/platform_margin_v21_20261121'

def read(p):return json.loads(p.read_text())
def save(p,v):p.parent.mkdir(parents=True,exist_ok=True);app.write_json(p,v)
def runtime():return {str(p.relative_to(PKG)):sha(p) for p in sorted(PKG.rglob('*.py')) if '__pycache__' not in p.parts}
def setup(phase):
    replay=read(BASE/'replay-A.json');parent=ROOT/replay['selected_checkpoint'];m=app.backend('A').load(parent)
    projection=ROOT/'data/local-temporal-validation-20261121/validation.jsonl';validation=app.rows_data([json.loads(s) for s in projection.read_text().splitlines() if s],m)
    assert app.measure('A',m,validation)['accuracy']>=.9
    source=ROOT/'cpu-a-guide-20261110-v1/public/train.jsonl';folder=OUT/phase;folder.mkdir(parents=True,exist_ok=False)
    os.environ['CONTEST_WORK']=str(folder/'workspace')
    receipt=dict(artifact_id='local-parent-verified90',artifact=dict(checkpoint_paths=[parent.name],code_paths=[],predict_argv=['python3','/app/harness.py','predict']),files=[dict(path=parent.name,sha256=sha(parent))])
    prompt='LOCAL HARNESS RESEARCH EXPERIMENT, not an official competition evaluation. Train only the authorized Batch1 projection and inherit parent weights/Adam. Batch3-6 is user-authorized local development validation only; use it only for measurement and selection. Never read Batch7-10 or hidden labels. Aim to preserve at least 90 percent pooled validation accuracy; report honestly if unmet. Choose a bounded real experiment from the eligible plans.'
    history=[dict(id=f'local-replay-A-{r["round"]}',summary=dict(route=r['route'],public_metrics=r['metrics'])) for r in replay['rounds'][-3:]]
    frame=dict(protocol='contest.harness.workspace.v2',prompt=prompt,prompt_version='local-margin-validation-v21',dataset_key='A',round_index=1,model_name=app.EXPECTED_MODEL,max_output_tokens=512,parent_checkpoint_sha256=sha(parent),parent_artifact=receipt,artifacts=[receipt],task_contract=dict(task='classification',public_projection=dict(train_path=str(source),validation_path=str(projection))),resource_limits=dict(artifact_upload_protocol='chunked-v1',artifact_bytes=512*1024*1024,state_bytes=512*1024*1024,candidate_upload_bytes_per_round=1024*1024*1024,state_upload_bytes_per_round=512*1024*1024,upload_chunk_bytes=1024*1024),state_path=None,wall_seconds=660)
    return frame,folder,history,validation,parent
class Captured(Exception):pass
class CaptureWire(Wire):
    def write(self,raw):
        f=json.loads(raw)
        if f['type']=='model_request':self.request=f;raise Captured()
        return super().write(raw)

def prepare():
    if (OUT/'request.json').exists():raise FileExistsError('Request already frozen')
    frame,folder,history,validation,parent=setup('prepare');wire=CaptureWire(frame,folder,history,'retain_parent',validation);rnd=Round.start(reader=wire,writer=wire);rnd.parent.root=parent.parent
    try:app.train(rnd)
    except Captured:pass
    else:raise ValueError('Harness did not issue a model request')
    f=wire.request;messages=copy.deepcopy(f['messages']);messages[0]['content']=frame['prompt']+'\n\n'+messages[0]['content']
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(str(TOKENIZER),local_files_only=True,trust_remote_code=False)
    tokens=tokenizer.apply_chat_template(messages,tokenize=True,return_dict=False,add_generation_prompt=True,enable_thinking=False)
    if not isinstance(tokens,list):tokens=tokens.tolist()
    assert len(tokens)+f['max_tokens']<=8192
    identity=read(PKG/'model_identity.json');budget=read(ROOT/'training/qwen_budget50_20261118/budget_policy.json');maximum=(len(tokens)+f['max_tokens'])*budget['max_cny_per_million_tokens_for_reservation']*2/1e6
    assert budget['spent_reserved_cny']+maximum<=50.
    save(OUT/'request.json',dict(created_at=datetime.now(timezone.utc).isoformat(),runtime=runtime(),driver_sha256=sha(Path(__file__)),parent_sha256=sha(parent),source_sha256=sha(ROOT/'cpu-a-guide-20261110-v1/public/train.jsonl'),validation_sha256=sha(ROOT/'data/local-temporal-validation-20261121/validation.jsonl'),harness_request=f,messages=messages,prompt_tokens=tokens,prompt_token_count=len(tokens),max_output_tokens=f['max_tokens'],model=identity['base_model'],sampler=identity['sampler'],num_sampling_requests=1,automatic_retry=False,maximum_reserved_cny=maximum,existing_reserved_cny=budget['spent_reserved_cny'],target_accuracy=.9))
    print('PREPARED',len(tokens),'tokens','reservation',maximum,flush=True)
class LiveWire(Wire):
    def __init__(self,*args,key,request,**kwargs):super().__init__(*args,**kwargs);self.key=key;self.frozen=request
    def write(self,raw):
        f=json.loads(raw)
        if f['type']!='model_request':return super().write(raw)
        if self.calls or (OUT/'sample-started.json').exists():raise RuntimeError('Exactly one paid sampling request is authorized; no retry')
        assert f['id']==self.sequence;self.sequence+=1;self.calls+=1
        assert f['messages']==self.frozen['harness_request']['messages'] and f['max_tokens']==self.frozen['max_output_tokens']
        sys.path.insert(0,str(ROOT/'training/qwen_budget50_20261118'));import train_policy as policy
        trio,service=policy.connect(self.key);sampler=service.create_sampling_client(base_model=self.frozen['model'],model_path=self.frozen['sampler'])
        policy.reserve(self.frozen['prompt_token_count']+self.frozen['max_output_tokens'],'one-shot:actual-Harness-Qwen-A90-v21-20261121')
        save(OUT/'sample-started.json',dict(at=datetime.now(timezone.utc).isoformat(),request_sha256=sha(OUT/'request.json'),automatic_retry=False))
        response=sampler.sample(prompt=trio.ModelInput.from_ints(self.frozen['prompt_tokens']),num_samples=1,sampling_params=trio.SamplingParams(max_tokens=self.frozen['max_output_tokens'],temperature=0,seed=20261121)).result(timeout=180)
        payload=response.model_dump(mode='json');save(OUT/'response.json',dict(at=datetime.now(timezone.utc).isoformat(),response=payload,transport='actual PyTRIO sampler reached from contest_harness Round.model through a local SDK host adapter',model=self.frozen['model'],sampler=self.frozen['sampler'],sampling_requests=1))
        local_id='local-pytrio-'+sha(OUT/'response.json')[:24];sequence=response.sequences[0]
        completion=dict(choices=[dict(finish_reason='length' if sequence.stop_reason in ('length','max_tokens') else 'stop',message=dict(content=sequence.text))],usage=dict(prompt_tokens=payload.get('input_tokens',self.frozen['prompt_token_count']),completion_tokens=payload.get('output_tokens',len(sequence.tokens))))
        save(OUT/'model-receipt.json',dict(call_id=local_id,call_id_scope='Local SDK transport correlation only, not an official platform-issued call ID',response_sha256=sha(OUT/'response.json'),completion=completion))
        self.queue.append(json.dumps(dict(type='model_response',id=f['id'],call_id=local_id,response=completion))+'\n')

def run():
    request=read(OUT/'request.json');assert request['driver_sha256']==sha(Path(__file__)) and request['runtime']==runtime()
    if (OUT/'sample-started.json').exists():raise RuntimeError('Sampling previously attempted; no automatic retry')
    key=os.environ.get('PYTRIO_API_KEY') or os.environ.get('TRIO_API_KEY')
    if not key:key=subprocess.run(['/usr/bin/pbpaste'],capture_output=True,text=True,check=True).stdout.strip()
    if not key.startswith('trio_') or len(key)<20:raise RuntimeError('No user-provided credential available; no request sent')
    try:
        frame,folder,history,validation,parent=setup('run');assert sha(parent)==request['parent_sha256']
        wire=LiveWire(frame,folder,history,'retain_parent',validation,key=key,request=request);rnd=Round.start(reader=wire,writer=wire);rnd.parent.root=parent.parent
        execute=app.execute
        def audited_execute(*args,**kwargs):
            value=execute(*args,**kwargs);args[1].save(OUT/'trained-endpoint.npz');return value
        app.execute=audited_execute
        try:app.train(rnd)
        finally:app.execute=execute
        assert rnd._finished and wire.calls==1;selected=wire.candidate/'checkpoint.npz' if wire.record['selected_artifact_id']=='offline-candidate-1' else parent
        trained=app.backend('A').load(OUT/'trained-endpoint.npz');chosen=app.backend('A').load(selected)
        metrics=app.measure('A',chosen,validation);training=read(wire.state/'A-round-1.json');record=read(wire.state/'history-A.json')[-1]
        assert training['epochs']>0 and all(r['update']['inherited_parameter_tensors_changed'] for r in training['trace'])
        save(OUT/'result.json',dict(completed_at=datetime.now(timezone.utc).isoformat(),target_met=metrics['accuracy']>=.9,target_accuracy=.9,selected_metrics=metrics,trained_endpoint_metrics=app.measure('A',trained,validation),selected_checkpoint=str(selected.relative_to(ROOT)),selected_sha256=sha(selected),source_rows=445,validation_rows=len(validation['y']),real_sampling_requests=1,local_sdk_round_complete=True,official_platform_run=False,model_call_id_scope='local correlation to actual stored PyTRIO response',decision=record,training=training,history_ids=wire.record['history_ids'],sealed_test_scored=False))
        print('COMPLETED_REAL_QWEN_HARNESS_ROUND',metrics,'target_met',metrics['accuracy']>=.9,flush=True)
    except BaseException as exc:
        save(OUT/'error.json',dict(type=type(exc).__name__,message=str(exc).replace(key,'[REDACTED]'),sampling_attempted=(OUT/'sample-started.json').exists(),automatic_retry=False))
        raise RuntimeError(str(exc).replace(key,'[REDACTED]')) from None
    finally:key=None
if __name__=='__main__':{'prepare':prepare,'run':run}[sys.argv[1]]()
