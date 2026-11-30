from common import *
import time,statistics,importlib.util
from contextlib import ExitStack
from unittest.mock import patch
import c_rmse_consistency,c_sensor_repair,source_baseline_recovery,source_support_guard,numeric_runtime
import source_score_expert as expert
r=json.loads((OUT/'sdk-efficient-runtime-v79-C-runtime/report.json').read_text());m=app.backend('C').load(ROOT/r['rounds'][-1]['checkpoint']);data={s:app.rows_data([json.loads(l) for l in (ROOT/'cpu-c-guide-20261110-v1/public'/f'{s}.jsonl').read_text().splitlines()],m)['x'] for s in ('train','validation')};ids=np.linspace(0,len(data['validation'])-1,128,dtype=int)
pairs=[(numeric_runtime,'predict_forest'),(c_rmse_consistency,'active'),(c_sensor_repair,'corrected'),(source_baseline_recovery,'analyze'),(source_baseline_recovery,'strong_from_analysis'),(source_support_guard,'analyze')];old={}
for module,_ in pairs:
 name=module.__name__;path=ROOT/'artifacts/contest-abc-c-baseline-floor-v75'/f'{name}.py';spec=importlib.util.spec_from_file_location('legacy_timing_'+name,path);v=importlib.util.module_from_spec(spec);spec.loader.exec_module(v);old[name]=v
rows=[]
for kind,mag in [('clean',0.),('gain',.01),('gain',.3),('noise',.03),('student',.08),('drop',.3)]:
 x=expert.perturb('C',data['validation'][ids],data['train'],m,737301,mag,kind);timings={'v75':[],'v79':[]};pred={}
 for rep in range(5):
  for version in (['v75','v79'] if rep%2==0 else ['v79','v75']):
   with ExitStack() as stack:
    if version=='v75':
     for module,name in pairs:stack.enter_context(patch.object(module,name,getattr(old[module.__name__],name)))
    for q in x[:8]:m.predict(q[None])
    tick=time.process_time();p=np.array([m.predict(q[None])[0] for q in x]);timings[version].append((time.process_time()-tick)*1000/len(x));pred[version]=p
  np.testing.assert_array_equal(pred['v75'],pred['v79'])
 rows.append(dict(kind=kind,magnitude=mag,cpu_ms_per_row={k:statistics.median(v) for k,v in timings.items()},all_measurements=timings));print(rows[-1],flush=True)
save('C-final-runtime-timing.json',dict(method='128 pointwise queries x 6 cases x 5 alternating repetitions; same trained checkpoint; all predictions exactly equal',summary={v:statistics.mean(r['cpu_ms_per_row'][v] for r in rows) for v in timings},cases=rows))
