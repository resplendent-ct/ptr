import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import sys,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'output/worst_efficiency_v35_20261125';SRC=ROOT/'artifacts/contest-abc-worst-efficiency-v35';sys.path[:0]=[str(SRC),str(SRC/'official-sdk')]
import contest_submission as app
import stream_contract as v
import test_prediction_contract as contract
report=dict(image=v.NEW,image_id=v.identity(v.NEW),cpu_limit=1,network='none',frozen={},adapted={},isolated={})
for key,pack in v.PACKAGES.items():
 cp=ROOT/f'outputs/efficiency-v33-20261124/selected-{key}/checkpoint.npz';m=app.backend(key).load(cp)
 rows=contract.rows(ROOT/pack/'public/validation.jsonl');data=app.rows_data(rows,m);expected=m.predict(data['x']);ids=np.linspace(0,len(rows)-1,128,dtype=int).tolist()
 report['frozen'][key]=v.stream(v.NEW,key,rows,list(range(len(rows))),expected)
 cases=[('frozen',cp,rows,m)]
 if key in ('A','B','C'):
  record=json.loads((OUT/f'sdk-worst-efficiency-v35-{key}/report.json').read_text())['rounds'][2];adapted=ROOT/record['checkpoint'];model=app.backend(key).load(adapted)
  shifted=contract.rows(OUT/f'sdk-worst-efficiency-v35-{key}/validation.jsonl');sd=app.rows_data(shifted,model)
  # Full changed-domain streams plus reordered, duplicate clean-domain queries.
  report['adapted'][key]=dict(shift=v.stream(v.NEW,key,shifted,list(range(len(shifted))),model.predict(sd['x']),adapted.parent),clean_reordered=v.stream(v.NEW,key,rows,ids[::-1]+ids[:8]*2,model.predict(data['x']),adapted.parent))
  cases.append(('adapted',adapted,shifted,model))
 for label,checkpoint,input_rows,model in cases:
  folder=OUT/'isolated'/key/label;folder.mkdir(parents=True);candidate=folder/'candidate';descriptor=app.package_candidate(key,checkpoint,candidate)
  assert 'stage_recovery.py' in descriptor['code_paths']
  checked={}
  for case in ('nested','outside','unset'):
   mounts,selected=contract.layout(folder/case,checkpoint,case,artifact=candidate)
   checked[case]=contract.stream(contract.command(SimpleNamespace(docker=v.DOCKER,image=v.NEW),mounts,selected,key,descriptor,candidate),key,[input_rows[i] for i in ids[:24]],model)
  mounts,selected=contract.layout(folder/'missing',checkpoint,'missing',artifact=candidate)
  checked['missing']=contract.failure(contract.command(SimpleNamespace(docker=v.DOCKER,image=v.NEW),mounts,selected,key,descriptor,candidate),input_rows[0],model.meta['task'])
  report['isolated'][key+'-'+label]=dict(files=1+len(descriptor['code_paths']),cases=checked)
 (OUT/'linux-verification.json').write_text(json.dumps(report,indent=2));print('PASSED',key,flush=True)
report['passed']=True;(OUT/'linux-verification.json').write_text(json.dumps(report,indent=2));print('LINUX VERIFIED',flush=True)
