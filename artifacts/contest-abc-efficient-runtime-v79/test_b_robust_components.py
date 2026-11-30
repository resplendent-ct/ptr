import copy,json,tempfile,unittest
from pathlib import Path
import numpy as np
import contest_submission as app
import source_denoising as denoise
ROOT=Path(__file__).resolve().parents[2]
class RobustComponentsTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  r=json.loads((ROOT/'output/worst_repair_v74_20261130/sdk-worst-repair-v74-B-rmse/report.json').read_text());cls.legacy=app.backend('B').load(ROOT/r['rounds'][-1]['checkpoint']);cls.model=copy.deepcopy(cls.legacy);denoise.state_of(cls.model)['component_df']=4.;cls.model.validate()
  cls.data=app.rows_data([json.loads(l) for l in (ROOT/'cpu-b-rul-20261110-v1/public/validation.jsonl').read_text().splitlines()][::47],cls.model)
 def test_single_batch_reload_and_metadata_immutable(self):
  m=self.model;x=self.data['x']+.03*np.random.default_rng(7703).normal(size=self.data['x'].shape)*np.asarray(m.meta['source_denoising']['scale']);before=json.dumps(m.meta,sort_keys=True);p=m.predict(x)
  np.testing.assert_allclose(p,[m.predict(q[None])[0] for q in x],rtol=1e-10,atol=1e-8);np.testing.assert_allclose(p[::-1],m.predict(x[::-1]),rtol=1e-10,atol=1e-8);self.assertEqual(before,json.dumps(m.meta,sort_keys=True))
  with tempfile.TemporaryDirectory() as td:
   path=Path(td)/'checkpoint.npz';m.save(path);np.testing.assert_array_equal(app.backend('B').load(path).predict(x),p)
 def test_clean_predictions_preserved(self):
  np.testing.assert_array_equal(self.model.predict(self.data['x']),self.legacy.predict(self.data['x']))
 def test_invalid_component_configuration_rejected(self):
  for value in (0.,-1.,8.,float('nan'),True):
   m=copy.deepcopy(self.model);denoise.state_of(m)['component_df']=value
   with self.assertRaises(ValueError):m.validate()
  m=copy.deepcopy(self.model);denoise.state_of(m)['correlated_prior']=False
  with self.assertRaises(ValueError):m.validate()
 def test_legacy_default_is_exact(self):
  import importlib.util
  path=ROOT/'artifacts/contest-abc-c-baseline-floor-v75/source_denoising.py';spec=importlib.util.spec_from_file_location('legacy_v75_denoising',path);legacy=importlib.util.module_from_spec(spec);spec.loader.exec_module(legacy)
  tau=denoise.state_of(self.legacy)['tau']
  for x in (self.data['x'],self.data['x']+.03*np.asarray(self.legacy.meta['source_denoising']['scale'])):
   for a,b in zip(legacy.posterior(self.legacy,x,tau,True),denoise.posterior(self.legacy,x,tau,True)):np.testing.assert_array_equal(a,b)
