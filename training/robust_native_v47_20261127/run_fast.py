import json,subprocess,time,os,hashlib,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'output/robust_native_v47_20261127';SCRIPT=ROOT/'training/robust_native_v47_20261127';SRC=ROOT/'artifacts/contest-abc-robust-native-v47-fast';python=str(ROOT/'.venv/bin/python')
while 'OPTIMIZED SDK EXACT' not in (OUT/'optimized-driver.log').read_text():
 if 'Traceback' in (OUT/'optimized-driver.log').read_text():raise RuntimeError('Optimized SDK failed')
 time.sleep(1)
# Wait until the non-timing correctness sweeps finish before timing this variant.
while 'COMPLETE confirmation.py' not in (OUT/'verification-driver.log').read_text():
 if 'Traceback' in (OUT/'verification-driver.log').read_text():raise RuntimeError('Verification failed')
 time.sleep(1)
env=dict(os.environ,LOCAL_STRESS_SEEDS='233093,239099',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
with (OUT/'fast-native-tests.log').open('w') as f:subprocess.run([python,'-m','unittest','discover','-p','test_*.py'],cwd=SRC,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
print('FAST TESTS PASSED',flush=True)
with (OUT/'C-sdk-v47-fast.log').open('w') as f:subprocess.run([python,str(SCRIPT/'sdk_replay.py'),'robust-native-v47-fast','C','-final'],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
a=json.loads((OUT/'sdk-robust-native-v47-C-confirm2/report.json').read_text())['rounds'];b=json.loads((OUT/'sdk-robust-native-v47-fast-C-final/report.json').read_text())['rounds'];assert len(a)==len(b)==10
for x,y in zip(a,b):
 for key in ['sha256','before','after','historical','clean_anchor','family']:assert x[key]==y[key],(x['round'],key)
print('FAST SDK EXACT',flush=True)
