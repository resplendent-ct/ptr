import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import sys,time,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];SRC=ROOT/'artifacts/contest-abc-c-speed-v49';sys.path[:0]=[str(SRC),str(SRC/'official-sdk')]
import contest_submission as app,c_fast_predict as fast
m=app.backend('C').load(ROOT/'output/robust_native_v47_20261127/sdk-c-speed-v49-C-runtime4/1/candidate/checkpoint.npz');x=np.ascontiguousarray(np.load(ROOT/'output/c_speed_v48_20261127/head-training.npz')['x'][:100000]);rows=[];expected=None;parallel=fast._packed_forest_run;single=fast._packed_forest_run;original=fast._forest_run
for mode in ['packed','original','original','packed','original','packed']:
 fast._packed_forest_run=parallel if mode=='packed' else None;cpu=time.process_time();wall=time.monotonic();p=fast.forest_predict(m,x,'native');r=dict(mode=mode,cpu=time.process_time()-cpu,wall=time.monotonic()-wall);rows.append(r);print(r,flush=True)
 if expected is None:expected=p
 else:np.testing.assert_array_equal(p,expected)
(ROOT/'output/c_speed_v49_20261127/forest-thread-benchmark.json').write_text(json.dumps(rows,indent=2))
