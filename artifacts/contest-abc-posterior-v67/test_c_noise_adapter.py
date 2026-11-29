import copy,json,tempfile,unittest
from pathlib import Path
import numpy as np
import contest_submission as app
import c_noise_adapter as adapter
import stage_recovery as sr
from validation_workspace import NativeStore
ROOT=Path(__file__).resolve().parents[2]
class CurrentNoiseTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.model=app.backend('C').load(ROOT/'output/noise_residual_v65_20261129/direct-adapter-positive/checkpoint.npz')
  folder=ROOT/'output/rule_recovery_v64_20261129/sdk-rule-recovery-v64-C-linux-speed'
  cls.data={stage:app.rows_data((json.loads(l) for l in (folder/stage/'validation.jsonl').read_text().splitlines()[::120]),cls.model) for stage in ('clean','noise','shift','other')}
 def test_query_independence_reload_and_optimizer_unchanged(self):
  m=self.model;x=self.data['noise']['x'];state=json.dumps(m.meta,sort_keys=True);p=m.predict(x)
  np.testing.assert_allclose([m.predict(row[None,:])[0] for row in x],p,rtol=1e-11,atol=1e-8);np.testing.assert_allclose(m.predict(x[::-1]),p[::-1],rtol=1e-12,atol=1e-10);self.assertEqual(json.dumps(m.meta,sort_keys=True),state)
  with tempfile.TemporaryDirectory() as d:
   path=Path(d)/'checkpoint.npz';m.save(path);n=app.backend('C').load(path);np.testing.assert_array_equal(n.predict(x),p)
   for k in m.params:np.testing.assert_array_equal(m.params[k],n.params[k]);np.testing.assert_array_equal(m.first[k],n.first[k]);np.testing.assert_array_equal(m.second[k],n.second[k])
 def test_clean_and_affine_paths_unchanged(self):
  m=copy.deepcopy(self.model);m.meta['input_alignment']['inactive_adapter']['amount']=0.
  for stage in ('clean','shift','other'):
   x=self.data[stage]['x'];np.testing.assert_array_equal(m.predict(x),self.model.predict(x))
 def test_current_state_values_are_not_stale(self):
  m=copy.deepcopy(self.model);x=self.data['noise']['x'];p=m.predict(x);s=m.meta['input_alignment']['inactive_adapter'];s['values']=[v+1 for v in s['values']];q=m.predict(x);self.assertGreater(float(np.max(abs(q-p))),1.)
 def test_validation_cache_and_isolated_package(self):
  m=self.model;x=self.data['noise']['x'];np.testing.assert_allclose(sr.predict(m,x,native=NativeStore({},'C').predict),m.predict(x),rtol=1e-11,atol=1e-8)
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);m.save(p/'checkpoint.npz');app.package_candidate('C',p/'checkpoint.npz',p/'candidate');self.assertTrue((p/'candidate/c_noise_adapter.py').exists())
 def test_invalid_state_rejected(self):
  for field,value in [('amount',1.),('energy_low',-1.),('maximum',float('nan')),('source_sha256','x'*64)]:
   m=copy.deepcopy(self.model);m.meta['input_alignment']['inactive_adapter'][field]=value
   with self.assertRaises(ValueError):m.validate()
  m=copy.deepcopy(self.model);m.meta['input_alignment']['inactive_adapter']['std'][0][0]=0.
  with self.assertRaises(ValueError):m.validate()
 def test_provenance_and_total_parameter_budget(self):
  from source_score_expert import parameter_footprint
  m=self.model;state=m.meta['input_alignment']['inactive_adapter'];self.assertEqual(state['rows'],113089);self.assertLessEqual(parameter_footprint(m,m.meta['input_alignment']),99936)
 def test_noise_probe_precedes_affine_probe_when_offered(self):
  import continuation_policy,adaptive_policy
  plans={'inactive_source_adapter':dict(_noise_adapter=True,max_epochs=96),'sensor_recalibration':dict(max_epochs=8)}
  assessment=continuation_policy.assessment('C','parent',{'train_rows':1000,'validation_rows':1000},plans,[],600)
  result=adaptive_policy.enrich('C',assessment,[],{},self.model)
  self.assertEqual(result['eligible_routes'][0],'inactive_source_adapter')
if __name__=='__main__':unittest.main()
