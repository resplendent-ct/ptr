import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import sys,json,copy
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[2];S=R/'artifacts/contest-abc-posterior-v67';O=R/'output/posterior_refinement_v67_20261129';sys.path[:0]=[str(S),str(S/'official-sdk')]
import contest_submission as app,c_noise_prior as prior,c_prior_adapter as adapter
folder=R/'output/noise_residual_v65_20261129/sdk-noise-residual-v65-C-linux-release';run=json.loads((folder/'report.json').read_text());parent=app.backend('C').load(R/run['rounds'][3]['checkpoint'])
def read(stage,split):return app.rows_data((json.loads(l) for l in (folder/stage/f'{split}.jsonl').read_text().splitlines()),parent)
# Research checkpoint attachment reproduces a prior fitted only to clean train.
# The full SDK run must fit this prior during the actual initial source round.
native=copy.deepcopy(parent);native.meta.pop('input_alignment');prior.initialize(native,read('clean','train')['x']);parent.meta['c_noise_prior']=native.meta['c_noise_prior'];parent.validate()
tr=read('noise','train');va=read('noise','validation');plans=adapter.offer('C',parent,{},tr);assert plans;dest=O/'direct-prior-adapter';dest.mkdir();result=adapter.execute(parent,tr,va,next(iter(plans.values())),dest,600,measure=app.measure,improves=app.improves,write_json=app.write_json);print(result,flush=True);assert result['best_epoch'];candidate=app.backend('C').load(dest/'checkpoint.npz');x=va['x'][::211];p=candidate.predict(x);np.testing.assert_allclose([candidate.predict(row[None,:])[0] for row in x],p,rtol=1e-11,atol=1e-8)
for name in parent.params:
 np.testing.assert_array_equal(candidate.params[name],parent.params[name]);np.testing.assert_array_equal(candidate.first[name],parent.first[name]);np.testing.assert_array_equal(candidate.second[name],parent.second[name])
for stage in ('clean','shift','other'):
 x=read(stage,'validation')['x'];np.testing.assert_array_equal(parent.predict(x),candidate.predict(x))
app.package_candidate('C',dest/'checkpoint.npz',dest/'candidate');print('DIRECT AND PACKAGING PASS',flush=True)
