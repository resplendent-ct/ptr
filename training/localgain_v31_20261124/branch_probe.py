"""Read-only diagnostics of frozen-branch directions; not trained/deployable candidates."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import json,sys
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[2];src=root/'artifacts/contest-abc-localgain-v31';sys.path[:0]=[str(src),str(src/'official-sdk')]
import contest_submission as app
from selection_rules import nasa_score
import source_compensation as comp
import source_spectral_mix as spectral
out=root/'output/localgain_v31_20261124/branch-probe';out.mkdir(exist_ok=True)
protocol={'C_residual_strength':[.05,.1,.15,.25],'C_direct_strength':[.05,.1,.15,.25],'B_energy_strength':[.25,.5,.75,1.],'B_kernel_strength':[.25,.5,.75,1.],'scope':'diagnostic weight directions only, not continuation or submission evidence'}
(out/'protocol.json').write_text(json.dumps(protocol,indent=2))
for key,package in [('B','cpu-b-rul-20261110-v1'),('C','cpu-c-guide-20261110-v1')]:
 m=app.backend(key).load(root/'outputs/prototypes-v26-20261122'/f'selected-{key}/checkpoint.npz')
 with (root/package/'public/validation.jsonl').open() as f:d=app.rows_data((json.loads(l) for l in f),m)
 base=app.measure(key,m,d);rows=[]
 if key=='C':
  _,logit=m.forward(m.normalized(d['x']));raw=np.maximum(0,logit[:,0]*m.meta['target_scale']+m.meta['target_mean'])
  r,q=comp.outputs(m,d['x']);cap=m.meta['source_compensation']['cap'];directions=(cap*np.tanh(r/cap),cap*np.tanh((q-raw)/cap))
  configs=[dict(residual_strength=a,direct_strength=b) for a in protocol['C_residual_strength'] for b in protocol['C_direct_strength']]
 else:
  state=m.meta['source_spectral_mix'];original=state['steps'];state['steps']=0;raw=m.predict(d['x']);state['steps']=original
  kernel,energy=spectral.heads(m,d['x']);configs=[dict(energy_strength=a,kernel_strength=b) for a in protocol['B_energy_strength'] for b in protocol['B_kernel_strength']]
 for cfg in configs:
  pred=np.maximum(0,raw+cfg['residual_strength']*directions[0]+cfg['direct_strength']*directions[1]) if key=='C' else spectral.mixture(raw,kernel,energy,dict(state,**cfg))[0]
  err=pred-d['y'];metrics=dict(mae=float(abs(err).mean()),rmse=float(np.sqrt((err*err).mean())))
  if key=='C':metrics['nasa_score']=nasa_score(pred,d['y'])
  allowed=app.improves(key,metrics,base)
  rows.append(dict(config=cfg,metrics=metrics,passes_pooled_guards=allowed))
 (out/f'{key}.json').write_text(json.dumps(dict(baseline=base,rows=rows),indent=2))
 print(key,json.dumps(sorted(rows,key=lambda r:r['metrics']['mae'])[:5]),flush=True)
