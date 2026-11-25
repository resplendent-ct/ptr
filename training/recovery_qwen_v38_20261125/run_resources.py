import subprocess,sys,json,hashlib
from pathlib import Path
p=Path(__file__).parent;root=p.parents[1];out=root/'output/recovery_qwen_v38_20261125';src=root/'artifacts/contest-abc-recovery-qwen-v38';freeze=json.loads((out/'confirmation-freeze.json').read_text())
for key in 'ABC':
 for version in ('score-aligned-v37','recovery-qwen-v38'):
  assert all(hashlib.sha256((src/f).read_bytes()).hexdigest()==d for f,d in freeze['source'].items())
  with (out/f'sdk-{version}-{key}.log').open('w') as f:subprocess.run([sys.executable,str(p/'sdk_replay.py'),version,key],stdout=f,stderr=subprocess.STDOUT,check=True,cwd=root)
  print('RESOURCE COMPLETE',key,version,flush=True)
