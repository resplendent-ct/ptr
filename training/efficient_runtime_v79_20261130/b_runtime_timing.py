from common import *
import time,statistics,importlib.util
from contextlib import ExitStack
from unittest.mock import patch
import numeric_runtime,stage_recovery,source_denoising,source_score_expert
import source_score_expert as expert
r=json.loads((ROOT/'output/bc_risk_control_v77_20261130/sdk-bc-risk-control-v77-B-main/report.json').read_text());m=app.backend('B').load(ROOT/r['rounds'][-1]['checkpoint']);data={s:app.rows_data([json.loads(l) for l in (ROOT/'cpu-b-rul-20261110-v1/public'/f'{s}.jsonl').read_text().splitlines()],m)['x'] for s in ('train','validation')};ids=np.linspace(0,len(data['validation'])-1,128,dtype=int)
pairs=[(numeric_runtime,'predict_forest'),(stage_recovery,'route_indices'),(source_denoising,'physical_route'),(source_score_expert,'residual')];old={}
for module,_ in pairs:
 name=module.__name__;path=ROOT/'artifacts/contest-abc-bc-risk-control-v77'/f'{name}.py';spec=importlib.util.spec_from_file_location('legacy_timing_'+name,path);v=importlib.util.module_from_spec(spec);spec.loader.exec_module(v);old[name]=v
rows=[]
for kind,mag in [('clean',0.),('gain',.01),('gain',.3),('noise',.03),('student',.08),('drop',.3)]:
 x=expert.perturb('B',data['validation'][ids],data['train'],m,737301,mag,kind);timings={'v77':[],'v78':[]};pred={}
 for rep in range(5):
  for version in (['v77','v78'] if rep%2==0 else ['v78','v77']):
   with ExitStack() as stack:
    if version=='v77':
     for module,name in pairs:stack.enter_context(patch.object(module,name,getattr(old[module.__name__],name)))
    for q in x[:8]:m.predict(q[None])
    tick=time.process_time();p=np.array([m.predict(q[None])[0] for q in x]);timings[version].append((time.process_time()-tick)*1000/len(x));pred[version]=p
  np.testing.assert_array_equal(pred['v77'],pred['v78'])
 rows.append(dict(kind=kind,magnitude=mag,cpu_ms_per_row={k:statistics.median(v) for k,v in timings.items()},all_measurements=timings));print(rows[-1],flush=True)
save('B-runtime-timing.json',dict(method='128 pointwise queries x 6 cases x 5 alternating repetitions; same trained checkpoint; all predictions exactly equal',summary={v:statistics.mean(r['cpu_ms_per_row'][v] for r in rows) for v in timings},cases=rows))
