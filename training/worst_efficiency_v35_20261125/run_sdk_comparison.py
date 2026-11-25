import subprocess,sys,json,time
from pathlib import Path
p=Path(__file__).parent;root=p.parents[1];out=root/'output/worst_efficiency_v35_20261125'
for key in 'ABC':
 for version in ('stage-recovery-v34','worst-efficiency-v35'):
  with (out/f'sdk-{version}-{key}.log').open('w') as f:subprocess.run([sys.executable,str(p/'sdk_replay.py'),version,key],stdout=f,stderr=subprocess.STDOUT,check=True,cwd=root)
  print('SDK COMPLETE',version,key,flush=True)
