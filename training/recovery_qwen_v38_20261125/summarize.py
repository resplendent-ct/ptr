import json,hashlib,copy
from pathlib import Path
from scoring import summarize
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'output/recovery_qwen_v38_20261125';SRC=ROOT/'artifacts/contest-abc-recovery-qwen-v38'
read=lambda p:json.loads(p.read_text())
r=dict(final_predictor='v37 unchanged; rejected floor not deployed',model='Qwen/Qwen3.8-27B',formal_submissions_this_turn=0,resource={},rejected_floor_confirmation=[],limitations=[])
freeze=read(OUT/'final-source-freeze.json');r['final_source_unchanged']=all(hashlib.sha256((SRC/f).read_bytes()).hexdigest()==d for f,d in freeze['source'].items());assert r['final_source_unchanged']
q=OUT/'qwen';receipts=[]
for p in sorted(q.glob('*.response.json')):
 x=read(p);receipts.append(dict(request=p.name.removesuffix('.response.json'),model=x['model'],sampler=x['sampler'],finish=x['stop_reason'],prompt_tokens=x['response'].get('input_tokens'),output_tokens=x['response'].get('output_tokens'),encoded_prompt_tokens=x['prompt_tokens'],generated_tokens=x['completion_tokens'],seconds=x['seconds'],text=x['text']))
a=read(q/'request-03-route.json');b=read(q/'request-04-base.json');assert a['messages']==b['messages'] and a['max_tokens']==b['max_tokens']
a=read(q/'request-06-route.json');b=read(q/'request-08-informed.json');aa=json.loads(a['messages'][-1]['content']);bb=json.loads(b['messages'][-1]['content']);bb['plans']['sensor_recalibration']['strategy']='clean_polish';bb['plans']['sensor_recalibration'].pop('input_update');bb['continuation_policy'].pop('recommended_first_probe');assert aa==bb and a['messages'][0]==b['messages'][0]
base=[x for x in receipts if x['sampler']=='Qwen/Qwen3.8-27B'];assert all(x['finish']=='stop' and set(json.loads(x['text']))=={'family','reason'} for x in base)
r['qwen']=dict(actual_sampling_requests=len(receipts),local_predispatch_failures=1,automatic_unknown_retry=False,base_valid_replies=len(base),tuned_truncated_replies=sum(x['finish']=='length' for x in receipts if x not in base),input_tokens=sum(x['prompt_tokens'] for x in receipts),output_tokens=sum(x['output_tokens'] for x in receipts),reserved_cny=sum(read(p)['reserved_cny'] for p in q.glob('*.started.json')),cost_is_reservation_not_invoice=True,paired_model_messages_identical=True,prompt_repair_only_two_semantic_fields=True,receipts=receipts)
r['live_recovery']=read(OUT/'guard-verification.json')['live_recovery']
for p in sorted(OUT.glob('recovery-qwen-v38-*-confirm*/report.json')):
 new=read(p);old=read(OUT/p.parent.name.replace('recovery-qwen-v38','score-aligned-v37')/'report.json');a=summarize(old);b=summarize(new)
 r['rejected_floor_confirmation'].append(dict(key=new['key'],scenario=new['scenario'],flow=new['flow'],rounds_each=len(new['rounds']),old_mean=a['raw_mean'],candidate_mean=b['raw_mean'],old_worst=a['raw_worst'],candidate_worst=b['raw_worst'],candidate_historical_min=b['historical_min_retention'],within_history_guard=b['historical_all_within_five_percent']))
assert sum(2*x['rounds_each'] for x in r['rejected_floor_confirmation'])==240
for key in 'ABC':
 pair={}
 for version in ('score-aligned-v37','recovery-qwen-v38'):
  x=read(OUT/f'sdk-{version}-{key}/report.json');assert len(x['rounds'])==10
  pair[version]=dict(cpu_seconds=sum(t['training_process_cpu_seconds'] for t in x['rounds']),wall_seconds=sum(t['training_wall_seconds'] for t in x['rounds']),uploaded_bytes=sum(sum(t['upload_bytes'].values()) for t in x['rounds']),model_requests=sum(t['model_calls'] for t in x['rounds']),context_bytes=sum(t['context_bytes'] for t in x['rounds']),epochs=sum((t.get('training') or {}).get('epochs',0) for t in x['rounds']),rounds=x['rounds'])
 old=pair['score-aligned-v37'];new=pair['recovery-qwen-v38']
 for a,b in zip(old['rounds'],new['rounds']):
  for field in ('before','after','historical','clean_anchor','projection'):assert a[field]==b[field],(key,a['round'],field)
 r['resource'][key]=dict(old={k:v for k,v in old.items() if k!='rounds'},new={k:v for k,v in new.items() if k!='rounds'},metrics_and_projection_identical=True,cpu_change_fraction=new['cpu_seconds']/old['cpu_seconds']-1,upload_change_fraction=new['uploaded_bytes']/old['uploaded_bytes']-1)
r['limitations']=['Final B strong development recovery remains MAE130.28, above clean109.77 and the provisional90% recovery threshold.', 'Extra source-floor improvement failed gradual confirmation and was rejected; final predictor gains over v37 are not claimed.', 'Real Qwen tests cover B planning contexts only; five valid base responses do not guarantee every future A/B/C decision.', 'Repaired SDK training reused actual responses only after exact request equality checks; replay wall time excludes original model latency.', 'Repeated public datasets and synthetic shifts are local evidence, not independent hidden test data or official score estimates.', 'Calibration memories remain bounded to three prior plus current; original clean reference separate.', 'CPU benchmark uses deterministic planner; actual Qwen token evidence and paired model test are separate.']
r['resource_scope']='One globally sequential paired local SDK run; actual training/upload accounting, simulated planner, no official platform requests.'
(OUT/'summary.json').write_text(json.dumps(r,indent=2,ensure_ascii=False)+'\n');print('SUMMARY READY',r['qwen']['actual_sampling_requests'],r['qwen']['input_tokens']+r['qwen']['output_tokens'])
