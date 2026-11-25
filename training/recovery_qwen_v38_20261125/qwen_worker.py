"""Bounded live sampler; credential remains only in process memory."""
import os,sys,json,time,getpass,hashlib,re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'output/recovery_qwen_v38_20261125/qwen'
OUT.mkdir(parents=True,exist_ok=True)
os.environ['PYTRIO_BASE_URL']='https://pytrio.com'
os.environ['PYTRIO_LOG_LEVEL']='WARNING'
os.environ['TOKENIZERS_PARALLELISM']='false'
def save(p,v):p.write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')
key=getpass.getpass('Authorized PyTRIO credential: ')
if not key.startswith('trio_'):raise SystemExit('Credential unavailable')
try:
 import pytrio as trio
 from transformers import AutoTokenizer
 trio.configure(home=str(OUT/'.runtime'),log_level='WARNING',retry_max_attempts=1,training_retry_timeout_seconds=60,control_retry_timeout_seconds=60,sampling_retry_timeout_seconds=60,actor_capacity_wait_timeout_seconds=180)
 service=trio.ServiceClient(api_key=key)
 identity=json.loads((ROOT/'artifacts/contest-abc-recovery-qwen-v38/model_identity.json').read_text())
 samplers={}
 tok=AutoTokenizer.from_pretrained(str(ROOT/'training/qwen_lora_20261118/model-cache/models/Qwen--Qwen3.8-27B/snapshots/master'),local_files_only=True,trust_remote_code=False)
 save(OUT/'status.json',dict(status='ready',model=identity['base_model'],sampler=identity['sampler'],maximum_calls=8,automatic_retry=False))
 print('READY',flush=True)
 tickets=[json.loads(p.read_text()) for p in OUT.glob('request-*.started.json')]
 count=len(tickets);reserved=sum(t['reserved_cny'] for t in tickets);deadline=time.monotonic()+7200
 while time.monotonic()<deadline and count<8 and not (OUT/'STOP').exists():
  pending=[p for p in sorted(OUT.glob('request-*.json')) if re.fullmatch(r'request-\d\d-[a-z]+\.json',p.name) and not (OUT/(p.stem+'.started.json')).exists()]
  if not pending:time.sleep(.5);continue
  p=pending[0];r=json.loads(p.read_text());maximum=min(int(r.get('max_tokens',384)),512)
  tokens=tok.apply_chat_template(r['messages'],tokenize=True,return_dict=False,add_generation_prompt=True,enable_thinking=False)
  if len(tokens)+maximum>8192:raise ValueError('Request token bound exceeded')
  amount=(len(tokens)+maximum)*18.53*2/1e6
  if reserved+amount>3.:raise ValueError('Session reservation limit exceeded')
  bp=ROOT/'training/qwen_budget50_20261118/budget_policy.json';budget=json.loads(bp.read_text())
  if budget['spent_reserved_cny']+amount>budget['incremental_budget_cny']:raise ValueError('Existing total budget limit exceeded')
  budget['spent_reserved_cny']+=amount;save(bp,budget)
  count+=1;reserved+=amount;start=time.monotonic()
  save(OUT/(p.stem+'.started.json'),dict(request_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),input_tokens=len(tokens),max_output_tokens=maximum,reserved_cny=amount,session_reserved_cny=reserved,automatic_retry=False))
  try:
   kind=r.get('sampler_kind','tuned')
   if kind not in ('tuned','base'):raise ValueError('Unknown sampler kind')
   if kind not in samplers:
    samplers[kind]=service.create_sampling_client(base_model=identity['base_model'],**({'model_path':identity['sampler']} if kind=='tuned' else {}))
   sampler=samplers[kind]
   response=sampler.sample(prompt=trio.ModelInput.from_ints(tokens),num_samples=1,sampling_params=trio.SamplingParams(max_tokens=maximum,temperature=0,seed=20261125)).result(timeout=240)
   payload=response.model_dump(mode='json');seq=response.sequences[0]
   save(OUT/(p.stem+'.response.json'),dict(model=identity['base_model'],sampler=identity['sampler'] if kind=='tuned' else identity['base_model'],response=payload,text=seq.text,stop_reason=seq.stop_reason,prompt_tokens=len(tokens),completion_tokens=len(seq.tokens),seconds=time.monotonic()-start,official_platform_call=False))
   print('COMPLETED',p.stem,'tokens',len(tokens)+len(seq.tokens),flush=True)
  except BaseException as exc:
   save(OUT/(p.stem+'.error.json'),dict(error_type=type(exc).__name__,seconds=time.monotonic()-start,usage_unknown=True,automatic_retry=False))
   print('CALL_FAILED',type(exc).__name__,flush=True);break
 save(OUT/'worker-final.json',dict(attempted_calls=count,reserved_cny=reserved))
except BaseException as exc:
 save(OUT/'worker-error.json',dict(error_type=type(exc).__name__,automatic_retry=False))
 print('WORKER_FAILED',type(exc).__name__,flush=True)
finally:key=None
