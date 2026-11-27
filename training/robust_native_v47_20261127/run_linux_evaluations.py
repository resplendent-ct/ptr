import json,subprocess,time,hashlib,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'output/robust_native_v47_20261127';SRC=ROOT/'artifacts/contest-abc-robust-native-v47-stable';SCRIPT=Path(__file__).parent
report=OUT/'sdk-robust-native-v47-stable-C-linux/report.json'
while not report.exists():
 if 'Traceback' in (OUT/'C-sdk-stable-linux.log').read_text():raise RuntimeError('Linux training failed')
 time.sleep(2)
r=json.loads(report.read_text());cp=ROOT/r['rounds'][0]['checkpoint'];shutil.copy2(cp,OUT/'linux-production-checkpoint.npz');digest=hashlib.sha256(cp.read_bytes()).hexdigest()
freeze=json.loads((OUT/'stable-confirmation-freeze.json').read_text());freeze.update(checkpoint_sha256=digest,environment='Linux/amd64 actual SDK first-round trained model, evaluated with portable numeric inputs')
(OUT/'linux-confirmation-freeze.json').write_text(json.dumps(freeze,indent=2))
fresh=dict(freeze,cases=[dict(seed=251117,magnitude=0.,kind='clean',legacy=False,quantized=False)])
for seed in [251117,257123]:
 for mag in [.0009,.009,.035,.09,.29]:
  for kind in ['offset','gain','noise','sparse','student_noise','drop_sensor']:
   for quantized in [False,True]:fresh['cases'].append(dict(seed=seed,magnitude=mag,kind=kind,legacy=False,quantized=quantized))
(OUT/'portable-fresh-freeze.json').write_text(json.dumps(fresh,indent=2))
for original,new,output,protocol in [('stable_evaluate.py','linux_evaluate.py','linux-development-results.json','linux-confirmation-freeze.json'),('stable_confirmation.py','linux_confirmation.py','linux-confirmation-results.json','linux-confirmation-freeze.json'),('stable_confirmation.py','portable_fresh.py','portable-fresh-results.json','portable-fresh-freeze.json')]:
 code=(SCRIPT/original).read_text().replace("__file__.replace('"+original+"'","__file__.replace('"+new+"'")
 code=code.replace("OUT/'stable-production-checkpoint.npz'","OUT/'linux-production-checkpoint.npz'").replace("OUT/'stable-confirmation-freeze.json'","OUT/'"+protocol+"'")
 code=code.replace("OUT/'stable-development-results.json'","OUT/'"+output+"'").replace("OUT/'stable-confirmation-results.json'","OUT/'"+output+"'")
 (SCRIPT/new).write_text(code)
 with (OUT/(new+'.log')).open('w') as f:subprocess.run([str(ROOT/'.venv/bin/python'),str(SCRIPT/new)],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
 print('COMPLETE',new,flush=True)
