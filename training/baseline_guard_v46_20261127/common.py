import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[key]='1'
import sys,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
SRC=ROOT/'artifacts/contest-abc-baseline-guard-v46'
OUT=ROOT/'output/baseline_guard_v46_20261127'
sys.path[:0]=[str(SRC),str(SRC/'official-sdk')]
import contest_submission as app
import source_support_guard as guard
from harness_c_v6.features import distances
BASE=ROOT/'cpu-c-guide-20261110-v1/checkpoint.npz'
MATURE=ROOT/'output/speed_guard_v43_20261127/replay-speed-guard-v43-C-bounded/1/candidate/checkpoint.npz'

def load():
    baseline=app.backend('C').load(BASE);m=app.backend('C').load(MATURE)
    data={s:app.rows_data([json.loads(line) for line in (BASE.parent/'public'/f'{s}.jsonl').read_text().splitlines()],baseline) for s in ('train','validation')}
    return baseline,m,data

def conditions(model,x):
    c=model.meta['source_support_guard']['condition']
    z=(x[:,c['setting_indices']]-np.asarray(c['setting_mean']))/np.asarray(c['setting_scale'])
    return distances(z,np.asarray(c['centers'])).argmin(1)

def transform(x,training,model,seed,mag,kind,legacy=False):
    scale=training.std(0);center=training.mean(0)
    sensors=np.array([json.loads(v)[0][1]=='sensors' for v in model.meta['paths']])
    rng=np.random.default_rng(seed)
    offset=rng.uniform(-mag,mag,x.shape[1])*scale*sensors
    gain=np.exp(rng.uniform(-mag,mag,x.shape[1])*sensors)
    if kind=='clean':return x
    if kind=='offset':return x+offset
    if kind=='gain':return x*gain
    if kind=='noise':return x+rng.normal(size=x.shape)*scale*mag*sensors
    if kind=='student_noise':return x+rng.standard_t(4 if legacy else 3,size=x.shape)*scale*mag*sensors/(1 if legacy else np.sqrt(3))
    if kind=='drop_sensor':
        q=x.copy()
        if legacy:
            j=int(rng.choice(np.flatnonzero(sensors)));q[:,j]=(1-mag)*q[:,j]+mag*center[j]
        else:
            chosen=rng.choice(np.flatnonzero(sensors),max(1,int(sensors.sum()*mag)),replace=False);q[:,chosen]=center[chosen]
        return q
    offset[rng.random(x.shape[1])<.8]=0
    return x+offset

def metrics(pred,y):
    e=pred-y
    return dict(rmse=float(np.sqrt(np.mean(e**2))),mae=float(np.mean(abs(e))),nasa_score=float(np.expm1(np.clip(np.where(e>0,e/10.,-e/13.),0,700)).sum()))
