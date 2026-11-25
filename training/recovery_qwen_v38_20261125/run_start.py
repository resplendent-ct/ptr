import subprocess,sys
from pathlib import Path
p=Path(__file__).parent;root=p.parents[1];out=root/'output/recovery_qwen_v38_20261125'
for key in 'ABC':
 with (out/f'start-{key}.log').open('w') as f:subprocess.run([sys.executable,str(p/'replay_start.py'),'recovery-qwen-v38',key,'--tag=-start'],cwd=root,stdout=f,stderr=subprocess.STDOUT,check=True)
 print('START VERIFIED',key,flush=True)
