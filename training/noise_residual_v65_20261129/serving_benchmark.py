import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import sys,time,json,statistics
from pathlib import Path
import numpy as np
R=Path('/workspace');O=R/'output/noise_residual_v65_20261129';version=sys.argv[1];suffix=os.environ.get('BENCH_SUFFIX','');sys.path[:0]=['/app','/app/official-sdk'];import contest_submission as app
result={}
for key in 'BC':
 folder=(R/'output/rule_recovery_v64_20261129/sdk-rule-recovery-v64-B-linux-speed') if key=='B' else O/('sdk-'+('rule-recovery-v64' if version=='robust-routing-v63' else 'noise-residual-v65')+'-C-linux-release')
 report=json.loads((folder/'report.json').read_text());model=app.backend(key).load(R/report['rounds'][-1]['checkpoint']);result[key]={};queries=[]
 for stage in ('clean','shift','noise','other'):
  rows=[json.loads(l) for l in (folder/stage/'validation.jsonl').read_text().splitlines()];ix=np.linspace(0,len(rows)-1,128,dtype=int);x=app.rows_data([rows[i] for i in ix],model)['x'];queries.append(x)
  expected=model.predict(x);single=np.array([model.predict(q[None,:])[0] for q in x]);np.testing.assert_allclose(single,expected,rtol=1e-10,atol=1e-8)
  repeats=[]
  for _ in range(5):
   t=time.perf_counter()
   for q in x:model.predict(q[None,:])
   repeats.append((time.perf_counter()-t)*1000/len(x))
  result[key][stage]=dict(ms_per_query=statistics.median(repeats),repeats=repeats)
 x=np.concatenate(queries);t=time.perf_counter();p=model.predict(x);result[key]['batch_seconds']=time.perf_counter()-t
 print(key,result[key],flush=True)
(O/f'serving-{version}{suffix}.json').write_text(json.dumps(result,indent=2))
