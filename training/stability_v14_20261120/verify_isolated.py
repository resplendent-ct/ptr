"""Exercise six frozen research endpoints through isolated official SDK prediction."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[2];P=ROOT/'artifacts/contest-abc-stability-v14';OUT=ROOT/'output/continuation_stability_v14_20261120/isolated-prediction'
sys.path[:0]=[str(P),str(P/'official-sdk')]
import test_cli_support as d
OUT.mkdir(exist_ok=True);d.OUT=OUT;report=[]
for key in 'ABC':
 for arm in ('matched','l2sp'):
  checkpoint=OUT.parent/'jobs'/f'{key}-full-{arm}-seed42'/'checkpoint.npz'
  assert checkpoint.exists();candidate=OUT/(key+'-'+arm);desc=d.app.package_candidate(key,checkpoint,candidate)
  result=d.predict_stream(candidate,key,d.spaced(d.rows(key,'train'),12),key+'-'+arm,desc=desc,order_test=True)
  report.append(dict(task=key,arm=arm,result=result,declared_files=len(desc['checkpoint_paths']+desc['code_paths'])))
d.write(OUT/'verification.json',dict(passed=True,results=report,uses_training_rows_only=True,development_or_external_scored=False))
print(json.dumps(dict(passed=True,isolated_frozen_candidates=len(report))))
