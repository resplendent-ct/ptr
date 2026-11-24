"""Source-only affine correction diagnostics; no deployable checkpoint."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import json,sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
root=Path(__file__).resolve().parents[2];src=root/'artifacts/contest-abc-localgain-v31';sys.path[:0]=[str(src),str(src/'official-sdk')]
import contest_submission as app
from selection_rules import nasa_score
out=root/'output/localgain_v31_20261124/affine-probe';out.mkdir(exist_ok=True)
protocol=dict(targets=['mse','huber20','huber50'],caps=[10.,30.,60.],strengths=[.25,.5,1.],fit='training features/targets only; validation selects bounded correction')
(out/'protocol.json').write_text(json.dumps(protocol,indent=2))
for key,package in [('B','cpu-b-rul-20261110-v1'),('C','cpu-c-guide-20261110-v1')]:
 model=app.backend(key).load(root/'outputs/prototypes-v26-20261122'/f'selected-{key}/checkpoint.npz');splits=[]
 for split in ('train','validation'):
  with (root/package/'public'/f'{split}.jsonl').open() as f:d=app.rows_data((json.loads(l) for l in f),model)
  splits.append((d,model.predict(d['x'])))
 (tr,p),(va,pv)=splits;base=app.measure(key,model,va);mean=p.mean();scale=p.std();design=np.c_[(p-mean)/scale,np.ones(len(p))];dv=np.c_[(pv-mean)/scale,np.ones(len(pv))];rows=[]
 for loss in protocol['targets']:
  def fn(coef):
   e=p+design@coef-tr['y'];delta=20 if loss=='huber20' else 50
   if loss=='mse':return (e@e)/len(e),2*design.T@e/len(e)
   clipped=np.clip(e,-delta,delta);return np.mean(np.where(abs(e)<=delta,e*e,2*delta*abs(e)-delta*delta)),2*design.T@clipped/len(e)
  opt=minimize(fn,np.zeros(2),jac=True,method='BFGS');coef=opt.x
  for cap in protocol['caps']:
   for strength in protocol['strengths']:
    pred=np.maximum(0,pv+strength*cap*np.tanh((dv@coef)/cap));e=pred-va['y'];metrics=dict(mae=float(abs(e).mean()),rmse=float(np.sqrt((e*e).mean())))
    if key=='C':metrics['nasa_score']=nasa_score(pred,va['y'])
    rows.append(dict(loss=loss,cap=cap,strength=strength,coef=coef.tolist(),metrics=metrics,passes=app.improves(key,metrics,base)))
 (out/f'{key}.json').write_text(json.dumps(dict(baseline=base,rows=rows),indent=2));print(key,json.dumps([r for r in rows if r['passes']]),flush=True)
