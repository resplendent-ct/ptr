import subprocess
from pathlib import Path
r=Path(__file__).resolve().parents[2];o=r/'output/robust_native_v47_20261127'
for name in ['stable_evaluate.py','stable_confirmation.py']:
 with (o/(name+'.log')).open('w') as f:subprocess.run([str(r/'.venv/bin/python'),str(Path(__file__).with_name(name))],cwd=r,stdout=f,stderr=subprocess.STDOUT,check=True)
 print('COMPLETE',name,flush=True)
