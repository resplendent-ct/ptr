"""Exactly one Qwen sampling request, then reproduce a frozen source-only run.

No browser credential discovery, no automatic sampling retry, no arbitrary code
execution from model output. Credentials are read only from an explicitly
provided environment variable or the user's clipboard and never persisted.
"""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[name]='1'
import copy,hashlib,importlib.util,json,math,subprocess,sys,time
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'output/A_batch_audit_20261121/qwen-reproduction'
V17=ROOT/'output/continuation_fusion_v17_20261121'
EVAL=ROOT/'output/A_batch_audit_20261121/local-validation/evaluation.json'
PKG=ROOT/'artifacts/contest-abc-fusion-v17'
TOKENIZER=ROOT/'training/qwen_lora_20261118/model-cache/models/Qwen--Qwen3.8-27B/snapshots/master'
sys.path[:0]=[str(PKG),str(PKG/'official-sdk')]
import numpy as np
import contest_submission as app
import fusion_training as fusion
import gas_pair

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def save(p,v):
    p.parent.mkdir(parents=True,exist_ok=True);app.write_json(p,v)
def now():return datetime.now(timezone.utc).isoformat()


def prepare():
    dest=OUT/'request.json'
    if dest.exists():raise FileExistsError(dest)
    evaluation=read(EVAL);assert evaluation['all_schema_checks_passed'] and not evaluation['sealed_test_evaluated']
    identity=read(PKG/'model_identity.json');protocol=read(V17/'protocol.json')
    job=next(j for j in protocol['jobs'] if j['id']=='A-fusion-anchor-lr2e-05-seed42')
    recipe=dict(job=job,parent=protocol['parents']['A'],source_sha256=protocol['source_sha256']['A'],
        expected_checkpoint_sha256=read(V17/'jobs'/job['id']/'result.json')['checkpoint']['sha256'],
        source_rows=445,method='fusion-aware source CE plus fixed-parent raw-probability KL; source-only pair/expert updates; inherited Adam and normalization; cosine LR from lr to 0.1*lr',
        validation_boundary='Local Batch 3-6 was evaluated once, never used for gradients or fitting statistics; Batch 7-10 remains sealed. No platform submission.')
    messages=[dict(role='system',content='You supervise reproducible CPU industrial-model experiments. This request is exact reproduction of an already frozen experiment, not hyperparameter search. Return exactly one JSON object with keys family and reason; no Markdown. The only allowed family is reproduce_frozen_v17. Do not change the supplied recipe or request hidden/test labels.'),
        dict(role='user',content=json.dumps(dict(task='A gas classification',request='Confirm and direct execution of this exact frozen source-only reproduction. Explain briefly why its results do not prove hidden-set generalization.',recipe=recipe),ensure_ascii=False))]
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(str(TOKENIZER),local_files_only=True,trust_remote_code=False)
    tokens=tokenizer.apply_chat_template(messages,tokenize=True,return_dict=False,add_generation_prompt=True,enable_thinking=False)
    if not isinstance(tokens,list):tokens=tokens.tolist()
    assert len(tokens)+384<=4096
    budget=read(ROOT/'training/qwen_budget50_20261118/budget_policy.json')
    reservation=(len(tokens)+384)*budget['max_cny_per_million_tokens_for_reservation']*2/1e6
    assert budget['spent_reserved_cny']+reservation<=budget['incremental_budget_cny']
    save(dest,dict(prepared_at=now(),model=identity['base_model'],sampler=identity['sampler'],messages=messages,prompt_tokens=tokens,
        prompt_token_count=len(tokens),max_output_tokens=384,num_samples=1,temperature=0,seed=20261121,retry_max_attempts=1,
        recipe=recipe,evaluation_sha256=sha(EVAL),driver_sha256=sha(Path(__file__)),maximum_reserved_cny=reservation,
        existing_shared_budget_cny=budget['incremental_budget_cny'],already_reserved_cny=budget['spent_reserved_cny']))
    print(json.dumps(dict(status='ready',model=identity['base_model'],sampler=identity['sampler'],prompt_tokens=len(tokens),maximum_reserved_cny=reservation),ensure_ascii=False))


def call():
    request=read(OUT/'request.json')
    if (OUT/'sample-started.json').exists():raise RuntimeError('Sampling was already attempted; never automatically repeat it')
    assert request['driver_sha256']==sha(Path(__file__)) and request['evaluation_sha256']==sha(EVAL)
    key=os.environ.get('PYTRIO_API_KEY') or os.environ.get('TRIO_API_KEY')
    if not key:
        key=subprocess.run(['/usr/bin/pbpaste'],capture_output=True,text=True,check=True).stdout.strip()
    if not key.startswith('trio_') or len(key)<20:raise RuntimeError('No user-provided PyTRIO credential; no request sent')
    try:
        sys.path.insert(0,str(ROOT/'training/qwen_budget50_20261118'))
        import train_policy as policy
        trio,service=policy.connect(key)
        sampler=service.create_sampling_client(base_model=request['model'],model_path=request['sampler'])
        policy.reserve(request['prompt_token_count']+request['max_output_tokens'],'one-shot:A-local-validation-reproduce-v17-20261121')
        save(OUT/'sample-started.json',dict(started_at=now(),request_sha256=sha(OUT/'request.json'),num_samples=1,maximum_reserved_cny=request['maximum_reserved_cny'],outcome='pending'))
        future=sampler.sample(prompt=trio.ModelInput.from_ints(request['prompt_tokens']),num_samples=1,
            sampling_params=trio.SamplingParams(max_tokens=request['max_output_tokens'],temperature=0,seed=request['seed']))
        response=future.result(timeout=180)
        payload=response.model_dump(mode='json')
        save(OUT/'response.json',dict(completed_at=now(),response=payload,model=request['model'],sampler=request['sampler'],num_sampling_requests=1,
            transport='direct PyTRIO SDK, not platform rnd.model; no fabricated platform call_id'))
        text=response.sequences[0].text
        if not isinstance(text,str) or not text.strip():raise ValueError('No decoded text in actual response')
        clean=text.strip()
        for marker in ('<|im_end|>','<|endoftext|>'):
            if clean.endswith(marker):clean=clean[:-len(marker)].rstrip()
        decision=json.loads(clean)
        if set(decision)!={'family','reason'} or decision['family']!='reproduce_frozen_v17' or not isinstance(decision['reason'],str) or not decision['reason'].strip():
            raise ValueError('Model response does not authorize the frozen action; no retry')
        save(OUT/'decision.json',dict(decision=decision,response_sha256=sha(OUT/'response.json'),valid=True))
        print('ONE_SAMPLE_COMPLETED_AND_VALIDATED',flush=True)
    except BaseException as exc:
        save(OUT/'error.json',dict(at=now(),error_type=type(exc).__name__,message=str(exc).replace(key,'[REDACTED]'),sample_attempted=(OUT/'sample-started.json').exists(),automatic_retry=False))
        raise RuntimeError(str(exc).replace(key,'[REDACTED]')) from None
    finally:key=None


def reproduce():
    request=read(OUT/'request.json');decision=read(OUT/'decision.json')
    assert decision['valid'] and decision['response_sha256']==sha(OUT/'response.json')
    if (OUT/'reproduction.json').exists():raise FileExistsError('Reproduction completed')
    protocol=read(V17/'protocol.json');recipe=request['recipe'];job=recipe['job']
    current_runtime={str(p.relative_to(PKG)):sha(p) for p in sorted(PKG.rglob('*.py')) if not p.name.startswith('test_') and '__pycache__' not in p.parts}
    assert current_runtime==protocol['runtime']
    parent_path=ROOT/recipe['parent']['path'];source=ROOT/'cpu-a-guide-20261110-v1/public/train.jsonl'
    assert sha(parent_path)==recipe['parent']['sha256'] and sha(source)==recipe['source_sha256']
    model=app.backend('A').load(parent_path);parent=copy.deepcopy(model)
    data=app.rows_data([json.loads(line) for line in source.read_text().splitlines()],model)
    model.meta['augmentation_epoch_origin']=model.meta['epochs']
    evidence=fusion.expert_evidence(model,data['x'],data['y'])
    teacher=gas_pair.softmax(parent.forward(parent.normalized(data['x']))[1])
    trace=[];started=time.monotonic()
    for epoch in range(1,job['epochs']+1):
        model.meta['learning_rate']=job['lr']*(.1+.9*.5*(1+math.cos(math.pi*(epoch-1)/(job['epochs']-1))))
        snapshot=app.epoch_snapshot(model,parent)
        loss,components=fusion.fit_epoch(model,data['x'],data['y'],evidence,training_seed=job['seed'],teacher=teacher,anchor=job['anchor'])
        trace.append(dict(epoch=epoch,loss=loss,components=components,update=app.require_epoch_update(model,snapshot)))
    dest=OUT/'checkpoint.npz';model.save(dest)
    expected=ROOT/read(V17/'jobs'/job['id']/'result.json')['checkpoint']['path']
    original=app.backend('A').load(expected);checks={}
    for group in ('params','first','second'):
        checks[group]=all(np.array_equal(getattr(model,group)[k],getattr(original,group)[k]) for k in getattr(model,group))
    checks['metadata']=model.meta==original.meta
    checks['checkpoint_sha256']=sha(dest)==recipe['expected_checkpoint_sha256']
    checks['source_prediction']=bool(np.array_equal(model.predict(data['x']),original.predict(data['x'])))
    assert all(checks.values()),checks
    save(OUT/'reproduction.json',dict(completed_at=now(),seconds=time.monotonic()-started,checks=checks,trace=trace,
        checkpoint_sha256=sha(dest),epochs=job['epochs'],source_rows=len(data['x']),new_validation_rescored=False,sealed_test_evaluated=False,
        qwen_sampling_requests=1,platform_submitted=False,decision_response_sha256=sha(OUT/'response.json')))
    print('REPRODUCED_IDENTICAL_CHECKPOINT',sha(dest),flush=True)


if __name__=='__main__':{'prepare':prepare,'call':call,'reproduce':reproduce}[sys.argv[1]]()
