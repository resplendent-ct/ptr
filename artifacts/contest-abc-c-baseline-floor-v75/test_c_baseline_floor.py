import copy,json,unittest
from pathlib import Path
import numpy as np
import contest_submission as app
import source_score_expert as expert
from c_rmse_consistency import validate_baseline_floor

class BaselineFloorTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.root=Path(__file__).resolve().parents[2]
  report=json.loads((cls.root/'output/c_baseline_floor_v75_20261130/sdk-c-baseline-floor-v75-C-main/report.json').read_text())
  cls.model=app.backend('C').load(cls.root/report['rounds'][0]['checkpoint'])
  cls.original=app.backend('C').load(cls.root/'cpu-c-guide-20261110-v1/checkpoint.npz')
  cls.data={s:app.rows_data([json.loads(l) for l in (cls.root/'cpu-c-guide-20261110-v1/public'/f'{s}.jsonl').read_text().splitlines()],cls.model) for s in ('train','validation')}
 def test_first_training_artifact_contains_guard(self):
  self.assertEqual(self.model.meta['c_baseline_floor'],dict(version=1,scale=.01,power=4,floor=.1))
  self.assertGreater(self.model.meta['steps'],self.original.meta['steps'])
 def test_recorded_mild_gain_no_longer_loses_to_original(self):
  x=expert.perturb('C',self.data['validation']['x'],self.data['train']['x'],self.model,737301,.01,'gain');y=self.data['validation']['y']
  rmse=lambda p:np.sqrt(np.mean((p-y)**2))
  self.assertLess(rmse(self.model.predict(x)),rmse(self.original.predict(x)))
 def test_clean_predictions_are_unchanged(self):
  old=copy.deepcopy(self.model);old.meta.pop('c_baseline_floor')
  x=self.data['validation']['x'];np.testing.assert_array_equal(self.model.predict(x),old.predict(x))
 def test_invalid_guard_is_rejected(self):
  model=copy.deepcopy(self.model);model.meta['c_baseline_floor']['floor']=float('nan')
  with self.assertRaises(ValueError):validate_baseline_floor(model)
