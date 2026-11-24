"""Final v31 artifact verification on complete selected checkpoints and SDK stream."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[key]='1'
import json,sys,hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'output/localgain_v31_20261124';SOURCE=ROOT/'artifacts/contest-abc-localgain-v31'
sys.path[:0]=[str(SOURCE),str(SOURCE/'official-sdk')]
import contest_submission as app
import test_prediction_contract as contract
# Reuse the already-reviewed request/response verifier without altering its logic.
import stream_contract as v
report=dict(image=v.NEW,image_id=v.identity(v.NEW),cpu_limit=1,memory='4g',network='none',cli={},isolated={},paid_calls=0)
for key,package in v.PACKAGES.items():
 cp=ROOT/'outputs/localgain-v31-20261124'/('selected-'+key)/'checkpoint.npz';m=app.backend(key).load(cp)
 rows=contract.rows(ROOT/package/'public/validation.jsonl');d=app.rows_data(rows,m);expected=m.predict(d['x']);ids=np.linspace(0,len(rows)-1,min(128,len(rows)),dtype=int).tolist()
 report['cli'][key]=dict(full=v.stream(v.NEW,key,rows,list(range(len(rows))),expected),reordered=v.stream(v.NEW,key,rows,ids[::-1]+ids[:8]*2,expected))
 folder=OUT/'isolated-final'/key;folder.mkdir(parents=True);candidate=folder/'candidate';descriptor=app.package_candidate(key,cp,candidate);assert 'source_energy_correction.py' in descriptor['code_paths']
 cases={}
 for case in ('nested','outside','unset'):
  mounts,selected=contract.layout(folder/case,cp,case,artifact=candidate);cases[case]=contract.stream(contract.command(SimpleNamespace(docker=v.DOCKER,image=v.NEW),mounts,selected,key,descriptor,candidate),key,[rows[i] for i in ids[:24]],m)
 mounts,selected=contract.layout(folder/'missing',cp,'missing',artifact=candidate);cases['missing']=contract.failure(contract.command(SimpleNamespace(docker=v.DOCKER,image=v.NEW),mounts,selected,key,descriptor,candidate),rows[0],m.meta['task'])
 report['isolated'][key]=dict(files=1+len(descriptor['code_paths']),cases=cases);(OUT/'linux-verification.json').write_text(json.dumps(report,indent=2));print('PASSED',key,report['cli'][key],flush=True)
report['passed']=True;(OUT/'linux-verification.json').write_text(json.dumps(report,indent=2))
print('LINUX VERIFICATION PASSED',flush=True)
