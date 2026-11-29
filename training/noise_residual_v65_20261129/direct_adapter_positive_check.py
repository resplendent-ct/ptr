import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import sys,json,copy,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'output/noise_residual_v65_20261129';SRC=ROOT/'artifacts/contest-abc-noise-residual-v65';sys.path[:0]=[str(SRC),str(SRC/'official-sdk')]
import contest_submission as app
import c_noise_adapter as adapter
import stage_recovery as sr
from validation_workspace import NativeStore
folder=ROOT/'output/rule_recovery_v64_20261129/sdk-rule-recovery-v64-C-linux-speed';run=json.loads((folder/'report.json').read_text());m=app.backend('C').load(ROOT/run['rounds'][3]['checkpoint'])
def data(stage,split):return app.rows_data((json.loads(l) for l in (folder/stage/f'{split}.jsonl').read_text().splitlines()),m)
tr=data('noise','train');va=data('noise','validation');plans=adapter.offer('C',m,{},tr);assert plans;dest=OUT/'direct-adapter-positive';dest.mkdir();result=adapter.execute(m,tr,va,next(iter(plans.values())),dest,600,measure=app.measure,improves=app.improves,write_json=app.write_json);print(result,flush=True);assert result['best_epoch']
c=app.backend('C').load(dest/'checkpoint.npz');x=va['x'][::200];p=c.predict(x);np.testing.assert_allclose([c.predict(row[None,:])[0] for row in x],p,rtol=1e-10,atol=1e-8);np.testing.assert_array_equal(c.predict(x[::-1]),p[::-1]);np.testing.assert_allclose(sr.predict(c,x,native=NativeStore({},'C').predict),p,rtol=1e-10,atol=1e-8)
for stage in ('clean','shift','other'):
 x=data(stage,'validation')['x'];np.testing.assert_array_equal(m.predict(x),c.predict(x))
for name in m.params:np.testing.assert_array_equal(c.params[name],m.params[name]);np.testing.assert_array_equal(c.first[name],m.first[name]);np.testing.assert_array_equal(c.second[name],m.second[name])
app.package_candidate('C',dest/'checkpoint.npz',dest/'candidate');assert (dest/'candidate/c_noise_adapter.py').is_file();print('PARITY AND PACKAGING PASS',flush=True)
