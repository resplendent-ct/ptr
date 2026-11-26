import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[n]='1'
import json,copy
from pathlib import Path
import numpy as np
import stream_contract as v
O=v.OUT;R=v.ROOT;app=v.app
report=json.loads((O/'source-envelope-v42-B-confirm1-gradual-final/report.json').read_text());cp=R/report['rounds'][-1]['checkpoint'];m=app.backend('B').load(cp)
original=v.contract.spaced(v.contract.rows(R/'cpu-b-rul-20261110-v1/public/validation.jsonl'),80);paths=[json.loads(p) for p in m.meta.get('raw_paths',m.meta['paths'])];rows=[]
for level in (0.,.25,.5,.75,1.):
 gain=np.exp(np.random.default_rng(32143).uniform(-.25*level,.25*level,34));data=app.rows_data(original,m)
 for row,x in zip(original,data['x']*gain):
  new=copy.deepcopy(row);new['id']='anchor-test-'+str(len(rows))
  for path,value in zip(paths,x):
   obj=new['inputs']
   for _,token in path[:-1]:obj=obj[token]
   obj[path[-1][1]]=float(value)
  rows.append(new)
data=app.rows_data(rows,m);ids=list(range(len(rows)-1,-1,-1))+list(range(20))*2
r=v.stream(v.NEW,'B',rows,ids,m.predict(data['x']),cp.parent);s=m.meta['input_alignment'];r.update(checkpoint=str(cp.relative_to(R)),active_anchor=bool(s.get('risk_anchor')),memory_anchors=sum(bool(e.get('risk_anchor')) for e in s.get('memories',[])))
assert r['active_anchor'] and r['memory_anchors']
(O/'anchor-image-verification.json').write_text(json.dumps(r,indent=2)+'\n');print('ANCHORS VERIFIED',flush=True)
