import json,subprocess,time,hashlib,shutil,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'output/robust_native_v47_20261127';SCRIPT=ROOT/'training/robust_native_v47_20261127';SRC=ROOT/'artifacts/contest-abc-robust-native-v47';python=str(ROOT/'.venv/bin/python')
while 'SDK COMPLETE' not in (OUT/'C-sdk-v47-final.log').read_text():
 if 'Traceback' in (OUT/'C-sdk-v47-final.log').read_text():raise RuntimeError('SDK candidate failed')
 time.sleep(2)
# Matched baseline runs with identical transform parameters and fresh timing.
import os
env=dict(os.environ,LOCAL_STRESS_SEEDS='233093,239099')
with (OUT/'C-sdk-v45-final.log').open('w') as f:subprocess.run([python,str(SCRIPT/'sdk_replay.py'),'resource-recovery-v45','C','-confirm2'],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
print('PAIRED SDK COMPLETE',flush=True)
report=json.loads((OUT/'sdk-robust-native-v47-C-confirm2/report.json').read_text());cp=ROOT/report['rounds'][0]['checkpoint'];shutil.copy2(cp,OUT/'production-checkpoint.npz')
freeze=json.loads((OUT/'confirmation-freeze.json').read_text());freeze.update(checkpoint_sha256=hashlib.sha256(cp.read_bytes()).hexdigest(),sources={str(p.relative_to(SRC)):hashlib.sha256(p.read_bytes()).hexdigest() for p in SRC.rglob('*.py')});(OUT/'confirmation-freeze.json').write_text(json.dumps(freeze,indent=2))
for name in ['evaluate.py','confirmation.py']:
 p=SCRIPT/name;s=p.read_text().replace("OUT/'best-probe-checkpoint.npz'","OUT/'production-checkpoint.npz'")
 if name=='evaluate.py':s=s.replace("'development-results.json'","'final-development-results.json'")
 p.write_text(s)
 with (OUT/('final-'+name+'.log')).open('w') as f:subprocess.run([python,str(p)],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
 print('COMPLETE',name,flush=True)
