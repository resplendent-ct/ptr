"""Diagnostic continuation of the source-kernel probe with asymmetric bounds."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import json,sys
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[2];src=root/'artifacts/contest-abc-localgain-v31';sys.path[:0]=[str(src),str(src/'official-sdk')]
import contest_submission as app
from selection_rules import nasa_score
out=root/'output/localgain_v31_20261124/C-kernel';r=json.loads((out/'results.json').read_text());base=r['protocol']['baseline']
with (root/'cpu-c-guide-20261110-v1/public/validation.jsonl').open() as f:y=np.asarray([json.loads(l)['answer'] for l in f])
protocol=dict(positive_factors=[.25,.5,1.],caps=[10.,30.],strengths=[.5,1.],basis='reuse source-only kernel fits; no refitting');(out/'risk-gate-protocol.json').write_text(json.dumps(protocol,indent=2));rows=[]
for p in out.glob('pred-*.npz'):
 with np.load(p) as v:res=v['residual'];parent=v['parent']
 for factor in protocol['positive_factors']:
  for cap in protocol['caps']:
   residual=cap*np.tanh(res/cap);residual=np.where(residual>0,residual*factor,residual)
   for strength in protocol['strengths']:
    gate=np.clip((120.-parent)/30.,0,1);pred=np.maximum(0,parent+strength*gate*residual);e=pred-y;m=dict(mae=float(abs(e).mean()),rmse=float(np.sqrt((e*e).mean())),nasa_score=nasa_score(pred,y));rows.append(dict(head=p.stem,positive=factor,cap=cap,strength=strength,metrics=m,passes=app.improves('C',m,base)))
passed=sorted([v for v in rows if v['passes']],key=lambda v:v['metrics']['mae']);(out/'risk-gate-results.json').write_text(json.dumps(dict(rows=rows,passed=passed),indent=2));print(json.dumps(passed[:10]),flush=True)
