from pathlib import Path
root=Path(__file__).resolve().parents[2]
s=(root/'training/score_aligned_v37_20261125/sdk_replay.py').read_text()
s=s.replace('"""Matched ten-round real-SDK recurrence replay; explicit deterministic model surrogate.""""','"""Three local SDK rounds using the real, exactly bound Qwen sampler."""')
s=s.replace("ROOT/'output/score_aligned_v37_20261125'/('sdk-'+version+'-'+key)","ROOT/'output/recovery_qwen_v38_20261125'/('live-sdk-'+version+'-'+key)")
a=s.index('class DecisionWire(Wire):');b=s.index('sha=lambda p:',a)
s=s[:a]+'''class DecisionWire(Wire):
 def write(self,raw):
  frame=json.loads(raw)
  if frame['type']!='model_request':return super().write(raw)
  if self.calls:raise RuntimeError('Live study permits one completed model request per round; malformed output is a failed round')
  assert frame['id']==self.sequence;self.sequence+=1;self.calls+=1
  self.context_bytes=len(frame['messages'][-1]['content'].encode())
  qdir=ROOT/'output/recovery_qwen_v38_20261125/qwen'
  offset=2 if version=='score-aligned-v37' else 5
  stem='request-'+str(offset+self.frame['round_index']).zfill(2)+'-route'
  request=qdir/(stem+'.json')
  if request.exists():raise RuntimeError('Prior live request exists; no repeated call')
  request.write_text(json.dumps(dict(messages=frame['messages'],max_tokens=frame['max_tokens'],sdk_request=frame),indent=2))
  deadline=time.monotonic()+300
  response=qdir/(stem+'.response.json');error=qdir/(stem+'.error.json')
  while not response.exists():
   if error.exists() or time.monotonic()>deadline:raise RuntimeError('Live Qwen request failed or timed out; no automatic resubmission')
   time.sleep(.25)
  payload=json.loads(response.read_text());self.live=payload
  call_id='local-pytrio-'+hashlib.sha256(response.read_bytes()).hexdigest()[:24]
  completion=dict(choices=[dict(finish_reason='length' if payload['stop_reason'] in ('length','max_tokens') else 'stop',message=dict(content=payload['text']))],usage=dict(prompt_tokens=payload['prompt_tokens'],completion_tokens=payload['completion_tokens'],total_tokens=payload['prompt_tokens']+payload['completion_tokens']))
  self.queue.append(json.dumps(dict(type='model_response',id=frame['id'],call_id=call_id,response=completion))+'\\n')
''' +s[b:]
s=s.replace("['clean','clean','shift','shift','other','other','clean','shift','other','clean']","['clean','shift','shift']")
s=s.replace("scope='Local real SDK and actual training; deterministic planner surrogate. No paid or platform calls.'","scope='Local SDK adapter and actual training with real Qwen sampler; not official platform evaluation.'")
s=s.replace("assert len(records)==10","assert len(records)==3")
s=s.replace("records.append(dict(round=i,stage=stage,","records.append(dict(qwen=dict(text=wire.live['text'],stop_reason=wire.live['stop_reason'],prompt_tokens=wire.live['prompt_tokens'],completion_tokens=wire.live['completion_tokens'],seconds=wire.live['seconds']),round=i,stage=stage,")
(root/'training/recovery_qwen_v38_20261125/live_sdk.py').write_text(s)
