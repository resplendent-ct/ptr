import json,subprocess,time,os,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'output/robust_native_v47_20261127';SCRIPT=ROOT/'training/robust_native_v47_20261127';SRC=ROOT/'artifacts/contest-abc-robust-native-v47';python=str(ROOT/'.venv/bin/python')
while 'SDK COMPLETE' not in (OUT/'C-sdk-v45-final.log').read_text():
 if 'Traceback' in (OUT/'C-sdk-v45-final.log').read_text():raise RuntimeError('Baseline SDK failed')
 time.sleep(1)
env=dict(os.environ,LOCAL_STRESS_SEEDS='233093,239099',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
with (OUT/'native-tests-final.log').open('w') as f:subprocess.run([python,'-m','unittest','discover','-p','test_*.py'],cwd=SRC,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
print('NATIVE TESTS PASSED',flush=True)
with (OUT/'C-sdk-v47-optimized.log').open('w') as f:subprocess.run([python,str(SCRIPT/'sdk_replay.py'),'robust-native-v47','C','-optimized'],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
a=json.loads((OUT/'sdk-robust-native-v47-C-confirm2/report.json').read_text())['rounds'];b=json.loads((OUT/'sdk-robust-native-v47-C-optimized/report.json').read_text())['rounds'];assert len(a)==len(b)==10
for x,y in zip(a,b):
 for key in ['sha256','before','after','historical','clean_anchor','family']:assert x[key]==y[key],(x['round'],key)
print('OPTIMIZED SDK EXACT',flush=True)
freeze=json.loads((OUT/'confirmation-freeze.json').read_text());freeze['sources']={str(p.relative_to(SRC)):hashlib.sha256(p.read_bytes()).hexdigest() for p in SRC.rglob('*.py')};(OUT/'confirmation-freeze.json').write_text(json.dumps(freeze,indent=2));(OUT/'EVALUATION_HOLD').unlink()
