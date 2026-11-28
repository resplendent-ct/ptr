"""Published-source chronological simulation; not a hidden-platform reconstruction."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import sys,json,copy,time,hashlib
from pathlib import Path
from zipfile import ZipFile
import numpy as np
ROOT=Path(__file__).resolve().parents[2];SRC=Path(os.environ.get('A_RESEARCH_SOURCE',str(ROOT/'artifacts/contest-abc-conditional-recovery-v55')));OUT=ROOT/'output/a_prototypes_v56_20261128'
sys.path[:0]=[str(SRC),str(SRC/'official-sdk')]
import contest_submission as app
PARENT=ROOT/'outputs/efficiency-v33-20261124/selected-A/checkpoint.npz'
def batch(n):
 with ZipFile(ROOT/'data/raw/gas/source.zip') as f:lines=f.read(f'Dataset/batch{n}.dat').decode().splitlines()
 return dict(x=np.array([[float(v.split(':')[1]) for v in s.split()[1:]] for s in lines]),y=np.array([int(s.split()[0])-1 for s in lines]))
def subset(d,mask):return dict(x=d['x'][mask],y=d['y'][mask],groups=None,group_membership_known=False)
def split(d):
 q=d['x'].astype('<f8').copy();q[q==0]=0.;bucket=np.array([int(hashlib.sha256(row.tobytes()).hexdigest()[:16],16)/2**64 for row in q])
 return [subset(d,m) for m in (bucket<.32,(bucket>=.32)&(bucket<.4),bucket>=.4)]
def combine(ds):return dict(x=np.concatenate([d['x'] for d in ds]),y=np.concatenate([d['y'] for d in ds]),groups=None,group_membership_known=False)
def dataset():
 m=app.backend('A').load(PARENT)
 ds=[app.rows_data([json.loads(l) for l in (ROOT/'cpu-a-guide-20261110-v1/public'/f'{s}.jsonl').read_text().splitlines()],m) for s in ('train','validation')]
 return m,*ds,{b:split(batch(b)) for b in range(3,10)}
def metrics(m,d):return app.measure('A',m,d)
