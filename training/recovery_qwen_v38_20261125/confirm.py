import subprocess,sys,json,hashlib
from pathlib import Path
p=Path(__file__).parent;root=p.parents[1];out=root/'output/recovery_qwen_v38_20261125';src=root/'artifacts/contest-abc-recovery-qwen-v38';key=sys.argv[1]
freeze=json.loads((out/'confirmation-freeze.json').read_text())
flows={'A':dict(confirm1=['recurring'],confirm2=['recurring']),'B':dict(confirm1=['abrupt','gradual','recurring'],confirm2=['abrupt','gradual','recurring']),'C':dict(confirm1=['recurring'],confirm2=['gradual'])}
for scenario,flow_list in flows[key].items():
 for flow in flow_list:
  for version in ('score-aligned-v37','recovery-qwen-v38'):
   assert all(hashlib.sha256((src/f).read_bytes()).hexdigest()==d for f,d in freeze['source'].items())
   with (out/f'{version}-{key}-{scenario}-{flow}.log').open('w') as f:subprocess.run([sys.executable,str(p/'replay.py'),version,key,'--scenario',scenario,'--flow',flow],stdout=f,stderr=subprocess.STDOUT,check=True,cwd=root)
  print('CONFIRMED',key,scenario,flow,flush=True)
