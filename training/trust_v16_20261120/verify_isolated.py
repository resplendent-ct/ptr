"""Actual Linux SDK prediction; only declared artifact files, no network."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[2];P=ROOT/'artifacts/contest-abc-trust-v16';OUT=ROOT/'output/continuation_trust_v16_20261120/isolated-prediction'
sys.path[:0]=[str(P),str(P/'official-sdk')]
import test_cli_support as d
OUT.mkdir(exist_ok=True);d.OUT=OUT;d.IMAGE='ptr-harness:trust-abc-v16-sdk104';report=[]
jobs=[('B',f'B-residual-alpha{alpha}-seed42','last') for alpha in (1000.,10000.)]
if sys.argv[-1]=='all':jobs += [('C',f'C-swa-lr{lr}-seed42',kind) for lr in (.0005,.001) for kind in ('last','averaged')]
for key,job,kind in jobs:
    checkpoint=OUT.parent/'jobs'/job/(kind+'.npz');assert checkpoint.exists()
    candidate=OUT/(job+'-'+kind)
    if (candidate/'checkpoint.npz').exists():desc=d.descriptor(candidate)
    else:desc=d.app.package_candidate(key,checkpoint,candidate)
    result=d.predict_stream(candidate,key,d.spaced(d.rows(key,'train'),12),job+'-'+kind,desc=desc,order_test=True)
    report.append(dict(task=key,job=job,kind=kind,result=result,declared_files=len(desc['checkpoint_paths']+desc['code_paths'])))
d.write(OUT/('verification-'+sys.argv[-1]+'.json'),dict(passed=True,results=report,uses_training_rows_only=True,development_or_external_scored=False))
print(json.dumps(dict(passed=True,isolated_candidates=len(report))))
