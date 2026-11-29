import copy,json,tempfile,unittest
from pathlib import Path
import numpy as np
import contest_submission as app
import c_sensor_repair as repair
ROOT=Path(__file__).resolve().parents[2]
class SensorRepairTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  import stage_recovery as sr
  folder=ROOT/'output/supported_adaptation_v62_20261129/sdk-supported-adaptation-v62-C-linux-release'
  run=json.loads((folder/'report.json').read_text());m=app.backend('C').load(ROOT/run['rounds'][-1]['checkpoint']);cls.model=sr.reference_model(m,m.meta['input_alignment']['identity_model'])
  cls.train=app.rows_data([json.loads(l) for l in (folder/'clean/train.jsonl').read_text().splitlines()],cls.model)
  cls.data={k:app.rows_data([json.loads(l) for l in (folder/k/'validation.jsonl').read_text().splitlines()][::150],cls.model) for k in ('clean','noise')}
  repair.initialize(cls.model,cls.train['x'])
 def test_single_order_reload_and_no_mutation(self):
  m=self.model;x=self.data['clean']['x'];x=x.copy();x[:,4]+=x[:,4].std()*.01;before=json.dumps(m.meta,sort_keys=True);p=m.predict(x)
  np.testing.assert_allclose([m.predict(q[None])[0] for q in x],p,rtol=1e-11,atol=1e-8);np.testing.assert_allclose(m.predict(x[::-1]),p[::-1],rtol=1e-11,atol=1e-8);self.assertEqual(before,json.dumps(m.meta,sort_keys=True))
  with tempfile.TemporaryDirectory() as d:
   path=Path(d)/'checkpoint.npz';m.save(path);q=app.backend('C').load(path);np.testing.assert_allclose(q.predict(x),p,rtol=1e-12,atol=1e-9)
 def test_strong_anomalies_keep_existing_branch(self):
  from source_baseline_recovery import analyze
  m=self.model;x=self.data['noise']['x'];strong=analyze(m,x)[-1];self.assertTrue(np.any(strong));np.testing.assert_allclose(m.predict(x[strong]),m._predict_without_sensor_repair(x[strong]),rtol=1e-12,atol=1e-9)
 def test_cached_validation_and_packaging(self):
  from validation_workspace import NativeC
  m=self.model;x=self.data['clean']['x'];np.testing.assert_allclose(NativeC(m,x,{}).predict(m),m._predict_native(x),rtol=1e-11,atol=1e-8)
  with tempfile.TemporaryDirectory() as d:
   cp=Path(d)/'checkpoint.npz';m.save(cp);folder=Path(d)/'candidate';app.package_candidate('C',cp,folder);self.assertTrue((folder/'c_sensor_repair.py').is_file())
 def test_invalid_threshold_rejected(self):
  for value in (0.,float('nan'),float('inf')):
   m=copy.deepcopy(self.model);m.params['c_sensor_repair_thresholds'][0,0]=value
   with self.assertRaises(ValueError):m.validate()
 def test_thresholds_depend_only_on_training_inputs(self):
  m=copy.deepcopy(self.model);original=copy.deepcopy(m.meta.pop('c_sensor_repair'));repair.initialize(m,self.train['x']);self.assertEqual(original,m.meta['c_sensor_repair']);np.testing.assert_array_equal(m.params['c_sensor_repair_coefficients'],self.model.params['c_sensor_repair_coefficients'])
if __name__=='__main__':unittest.main()
