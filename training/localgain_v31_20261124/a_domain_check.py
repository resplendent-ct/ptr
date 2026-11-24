import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import json,sys
from pathlib import Path
from zipfile import ZipFile
import numpy as np
root=Path(__file__).resolve().parents[2];src=root/'artifacts/contest-abc-localgain-v31';sys.path[:0]=[str(src),str(src/'official-sdk')]
import contest_submission as app
with ZipFile(root/'data/raw/gas/source.zip') as z:lines=z.read('Dataset/batch10.dat').decode().splitlines()
x=[];y=[]
for line in lines:
 a=line.split();x.append([float(v.split(':')[1]) for v in a[1:]]);y.append(int(a[0])-1)
data=dict(x=np.asarray(x),y=np.asarray(y));rows={}
for name,path in [('parent',root/'outputs/prototypes-v26-20261122/selected-A/checkpoint.npz')]+[(f'seed{seed}',root/f'output/localgain_v31_20261124/A-long-confirm/anchor20_seed{seed}/checkpoint.npz') for seed in (42,43,44)]:rows[name]=app.measure('A',app.backend('A').load(path),data)
r=dict(scope='historically reused Batch10 diagnostic; not hidden or independent evaluation; no fitting to Batch10',rows=rows)
(root/'output/localgain_v31_20261124/A-domain-check.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
