from pathlib import Path
p=Path(__file__).parent;s=(p/'live_sdk.py').read_text()
s=s.replace("('live-sdk-'+version+'-'+key)","('repaired-live-sdk-'+version+'-'+key)")
a=s.index("  offset=2 if version");b=s.index("  payload=json.loads(response.read_text());self.live=payload",a)
s=s[:a]+'''  stem='request-05-route' if self.frame['round_index']==1 else 'request-08-informed'
  request=qdir/(stem+'.json');response=qdir/(stem+'.response.json')
  frozen=json.loads(request.read_text())
  if frozen['messages']!=frame['messages']:
   (self.folder/'unexpected-context.json').write_text(json.dumps(frame,indent=2))
   raise RuntimeError('Recorded Qwen response does not match this exact SDK request')
  assert frozen['max_tokens']==frame['max_tokens']
''' +s[b:]
s=s.replace("['clean','shift','shift'] if key=='B' else ['clean']","['clean','shift']").replace("(3 if key=='B' else 1)","2").replace("reused_identical_request=False","reused_identical_request=True")
s=s.replace("scope='Local SDK adapter and actual training with real Qwen sampler; not official platform evaluation.'","scope='Actual SDK training driven by recorded real Qwen responses to verified identical requests; no new paid calls during replay, not official platform evaluation.'")
(p/'repaired_live_sdk.py').write_text(s)
