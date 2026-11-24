import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import json,sys
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[2];src=root/'artifacts/contest-abc-localgain-v31';sys.path[:0]=[str(src),str(src/'official-sdk')]
import contest_submission as app
report={}
for key,package in [('B','cpu-b-rul-20261110-v1'),('C','cpu-c-guide-20261110-v1')]:
 m=app.backend(key).load(root/'outputs/prototypes-v26-20261122'/f'selected-{key}/checkpoint.npz');report[key]={}
 for split in ('train','validation'):
  with (root/package/'public'/f'{split}.jsonl').open() as f:d=app.rows_data((json.loads(l) for l in f),m)
  pred=m.predict(d['x']);error=pred-d['y'];cuts=[0,30,120,240,1000,4000] if key=='B' else [0,30,80,150,500]
  bands=[]
  for a,b in zip(cuts,cuts[1:]):
   mask=(d['y']>=a)&(d['y']<b)
   if mask.any():bands.append(dict(lower=a,upper=b,n=int(mask.sum()),bias=float(error[mask].mean()),mae=float(abs(error[mask]).mean()),rmse=float(np.sqrt((error[mask]**2).mean()))))
  report[key][split]=dict(metrics=app.measure(key,m,d),bias=float(error.mean()),bands=bands)
 print(key,json.dumps(report[key]),flush=True)
(root/'output/localgain_v31_20261124/diagnosis.json').write_text(json.dumps(report,indent=2))
