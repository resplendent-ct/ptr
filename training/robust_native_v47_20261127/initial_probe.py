import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import sys,json,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];SRC=ROOT/'artifacts/contest-abc-robust-native-v47';OUT=ROOT/'output/robust_native_v47_20261127';sys.path[:0]=[str(SRC),str(SRC/'official-sdk')]
import contest_submission as app
from harness_c_v6 import worker
from validation_workspace import NativeC
import source_support_guard as guard
import source_baseline_recovery as recovery
import source_robust_native as native
source=ROOT/'cpu-c-guide-20261110-v1';m=app.backend('C').load(source/'checkpoint.npz');b=app.backend('C').load(source/'checkpoint.npz');data={split:app.rows_data([json.loads(l) for l in (source/'public'/f'{split}.jsonl').read_text().splitlines()],m) for split in ('train','validation')};x=data['train']['x'];y=data['train']['y'];plan=app.plans_for('C',m,data['train'])['condition_capacity'];tick=time.process_time()
guard.initialize(m,x,y);recovery.initialize(m,x,y);worker.migrate(m,x,plan);native.initialize(m,x,y);print('INIT',time.process_time()-tick,dict(params=sum(v.size for v in m.params.values()),native=m.meta['source_robust_native']['augmented_rows']),flush=True)
q=data['validation']['x'].copy();rng=np.random.default_rng(184027);mask=np.array([json.loads(p)[0][1]=='sensors' for p in b.meta['paths']]);offset=rng.uniform(-.015,.015,24)*x.std(0)*mask;rng.uniform(-.015,.015,24);offset[rng.random(24)<.8]=0;q+=offset
vi=np.array(m.meta['source_support_guard']['condition']['sensor_indices']);res=np.asarray(m.meta['source_robust_native']['source_resolution']);qr=q.copy();use=res>0;qr[:,vi[use]]=np.rint(qr[:,vi[use]]/res[use])*res[use]
queries={'clean':data['validation']['x'],'sparse':q,'quantized':qr};spaces={k:NativeC(m,v,plan) for k,v in queries.items()};ready=worker.prepare_training(m,data['train'],plan);rows=[];best=float('inf');since=0
for epoch in range(81):
 scores={name:app.measure('C',m,dict(data['validation'],x=query),prediction=spaces[name].predict(m)) for name,query in queries.items()};r=dict(epoch=epoch,scores=scores,cpu=time.process_time()-tick);rows.append(r)
 if epoch%4==0:print(epoch,{k:v['rmse'] for k,v in scores.items()},'CPU',r['cpu'],flush=True)
 if epoch>=8 and scores['clean']['rmse']<best:
  best=scores['clean']['rmse'];since=0;m.save(OUT/f'probe-epoch-{epoch}.npz');os.replace(OUT/f'probe-epoch-{epoch}.npz',OUT/'best-probe-checkpoint.npz');(OUT/'best-probe.json').write_text(json.dumps(r,indent=2))
 else:since+=1
 (OUT/'initial-probe.json').write_text(json.dumps(dict(rows=rows),indent=2))
 if epoch>=80 or epoch>20 and since>=12:break
 worker.fit_epoch(m,data['train'],plan,prepared=ready)
print('DONE',epoch,'best',best,flush=True)
