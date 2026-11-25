import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import sys,json,hashlib,copy,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];SRC=ROOT/'artifacts/contest-abc-worst-efficiency-v35';OUT=ROOT/'output/worst_efficiency_v35_20261125';sys.path[:0]=[str(SRC),str(SRC/'official-sdk')]
import contest_submission as app
PACK={'A':'cpu-a-guide-20261110-v1','B':'cpu-b-rul-20261110-v1','C':'cpu-c-guide-20261110-v1'}
def dataset(key):
 m=app.backend(key).load(ROOT/f'outputs/stage-recovery-v34-20261125/selected-{key}/checkpoint.npz');ds=[]
 for split in ('train','validation'):
  with (ROOT/PACK[key]/'public'/f'{split}.jsonl').open() as f:ds.append(app.rows_data((json.loads(l) for l in f),m))
 return m,*ds

def transform(key,training,seed,magnitude,model):
 rng=np.random.default_rng(seed);d=training['x'].shape[1];g=np.ones(d);b=np.zeros(d)
 if key=='A':g=np.repeat(np.exp(rng.uniform(-magnitude,magnitude,16)),8);g[np.arange(16)*8+1]=1
 elif key=='B':g=np.exp(rng.uniform(-magnitude,magnitude,d))
 else:
  b=rng.uniform(-magnitude,magnitude,d)*training['x'].std(0)
  for i,p in enumerate(model.meta.get('raw_paths',model.meta['paths'])):
   if json.loads(p)[0][1]=='settings':b[i]=0
 return g,b
