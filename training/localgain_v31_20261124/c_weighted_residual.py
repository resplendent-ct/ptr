"""Small regularized source residual forests, with no physical identity metadata."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import json,sys,time
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
root=Path(__file__).resolve().parents[2];src=root/'artifacts/contest-abc-localgain-v31';sys.path[:0]=[str(src),str(src/'official-sdk')]
import contest_submission as app
import source_quantile_trees as trees
from selection_rules import nasa_score
out=root/'output/localgain_v31_20261124/C-weighted';out.mkdir(exist_ok=True)
m=app.backend('C').load(root/'outputs/prototypes-v26-20261122/selected-C/checkpoint.npz');data=[]
for split in ('train','validation'):
 with (root/'cpu-c-guide-20261110-v1/public'/f'{split}.jsonl').open() as f:d=app.rows_data((json.loads(l) for l in f),m)
 data.append((d,m.predict(d['x']),m.normalized(d['x'])))
(tr,p,x),(va,pv,xv)=data;base=app.measure('C',m,va)
configs=[dict(loss='squared_error',leaves=15,tail_scale=k) for k in (30.,60.,120.)]
protocol=dict(baseline=base,fit='source-only residual y-parent(x); fixed100 iterations; validation only selects guarded mixture',configs=configs,min_samples_leaf=500,l2_regularization=20.,learning_rate=.05,caps=[10.,30.],strengths=[.25,.5,1.],positive=[.5,1.])
(out/'protocol.json').write_text(json.dumps(protocol,indent=2));results=[]
for cfg in configs:
 weight=1+np.minimum(20.,np.maximum(0,p-tr['y'])/cfg['tail_scale'])**2
 est=HistGradientBoostingRegressor(loss=cfg['loss'],max_leaf_nodes=cfg['leaves'],max_iter=100,min_samples_leaf=500,l2_regularization=20.,learning_rate=.05,early_stopping=False,random_state=42).fit(x,tr['y']-p,sample_weight=weight)
 pred=est.predict(xv);name=cfg['loss']+'-'+str(cfg['tail_scale']);np.savez_compressed(out/(name+'.npz'),residual=pred,parent=pv)
 state,values=trees.export(est);(out/(name+'-state.json')).write_text(json.dumps(state));np.save(out/(name+'-values.npy'),values)
 scores=[]
 for cap in protocol['caps']:
  for strength in protocol['strengths']:
   for positive in protocol['positive']:
    corr=cap*np.tanh(pred/cap);corr=np.where(corr>0,corr*positive,corr);q=np.maximum(0,pv+strength*corr);e=q-va['y'];metrics=dict(mae=float(abs(e).mean()),rmse=float(np.sqrt((e*e).mean())),nasa_score=nasa_score(q,va['y']));scores.append(dict(cap=cap,strength=strength,positive=positive,metrics=metrics,passes=app.improves('C',metrics,base)))
 good=sorted([r for r in scores if r['passes']],key=lambda r:r['metrics']['mae']);result=dict(config=cfg,scores=scores,best=good[0] if good else None);results.append(result);(out/'results.json').write_text(json.dumps(dict(protocol=protocol,results=results),indent=2));print(json.dumps(result),flush=True)
