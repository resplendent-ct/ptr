"""Regression checks against the preceding serving implementation."""
import copy,importlib.util,json,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import contest_submission as app
ROOT=Path(__file__).resolve().parents[2]

def legacy(name):
 path=ROOT/'artifacts/contest-abc-robust-routing-v63'/f'{name}.py'
 spec=importlib.util.spec_from_file_location('legacy_'+name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

class RuntimeReuseTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.models={};cls.data={}
  for key,suffix in [('B','3'),('C','2')]:
   root=ROOT/f'output/robust_routing_v63_20261129/sdk-robust-routing-v63-{key}-linux-development{suffix}'
   r=json.loads((root/'report.json').read_text());m=app.backend(key).load(ROOT/r['rounds'][-1]['checkpoint']);cls.models[key]=m
   cls.data[key]=[app.rows_data((json.loads(l) for l in (root/stage/'validation.jsonl').read_text().splitlines()[::160]),m)['x'] for stage in ('clean','noise','shift','other')]
 def test_b_same_result_with_one_base_evaluation(self):
  import stage_recovery as current
  m=self.models['B'];fn=type(m)._predict_without_score_expert
  x=self.data['B'][0];calls=[]
  def counted(model,q):calls.append(len(q));return fn(model,q)
  with patch.object(type(m),'_predict_without_score_expert',counted):new=current.predict(m,x)
  new_calls=len(calls);calls.clear()
  with patch.object(type(m),'_predict_without_score_expert',counted):old=legacy('stage_recovery').predict(m,x)
  self.assertLess(new_calls,len(calls));np.testing.assert_array_equal(new,old)
  for x in self.data['B']:np.testing.assert_array_equal(current.predict(m,x),legacy('stage_recovery').predict(m,x))
 def test_c_shared_analysis_matches_separate_analysis(self):
  import stage_recovery as sr
  import c_sensor_repair,source_score_expert,c_rmse_consistency
  m=self.models['C'];m=sr.reference_model(m,m.meta['input_alignment']['identity_model'])
  for x in self.data['C']:
   expected=m._predict_native_base(x);expected=c_rmse_consistency.combine(m,x,expected);expected=source_score_expert.combine(m,x,expected);expected=c_sensor_repair.combine(m,x,expected)
   np.testing.assert_array_equal(m._predict_native(x),expected)
 def test_invalid_shape_still_rejected(self):
  with self.assertRaises(ValueError):self.models['C']._predict_native(np.zeros((1,23)))
 def test_conditional_fit_matches_original_equations(self):
  import c_sensor_repair,stage_recovery as sr
  m=self.models['C'];m=sr.reference_model(m,m.meta['input_alignment']['identity_model']);m=copy.deepcopy(m);m.meta.pop('c_sensor_repair');old=copy.deepcopy(m)
  root=ROOT/'cpu-c-guide-20261110-v1/public/train.jsonl';x=app.rows_data((json.loads(l) for l in root.read_text().splitlines()[::13]),m)['x']
  legacy('c_sensor_repair').initialize(old,x);c_sensor_repair.initialize(m,x)
  for name in c_sensor_repair.NAMES:np.testing.assert_allclose(m.params[name],old.params[name],rtol=1e-9,atol=1e-9)
if __name__=='__main__':unittest.main()
