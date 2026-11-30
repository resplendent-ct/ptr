import copy,importlib.util,json,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import contest_submission as app
import c_rmse_consistency,c_sensor_repair,source_baseline_recovery,source_support_guard
from validation_workspace import NativeC,NativeStore

ROOT=Path(__file__).resolve().parents[2]
def legacy(name):
 path=ROOT/'artifacts/contest-abc-c-baseline-floor-v75'/f'{name}.py'
 spec=importlib.util.spec_from_file_location('legacy_final_'+name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

class FinalRuntimeTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  import source_score_expert as expert
  r=json.loads((ROOT/'output/c_baseline_floor_v75_20261130/sdk-c-baseline-floor-v75-C-main/report.json').read_text());cls.model=app.backend('C').load(ROOT/r['rounds'][1]['checkpoint']);cls.final=app.backend('C').load(ROOT/r['rounds'][-1]['checkpoint'])
  ds={s:app.rows_data([json.loads(l) for l in (ROOT/'cpu-c-guide-20261110-v1/public'/f'{s}.jsonl').read_text().splitlines()[::35]],cls.model)['x'] for s in ('train','validation')}
  cls.cases=[expert.perturb('C',ds['validation'],ds['train'],cls.model,737301,mag,kind) for kind,mag in [('clean',0.),('gain',.01),('gain',.3),('noise',.03),('drop',.3)]]
 def test_quick_validation_includes_saved_baseline_floor(self):
  model=copy.deepcopy(self.model)
  for x in self.cases:
   w=NativeC(model,x,{})
   for delta in (0.,.001):
    model.params['b2']+=delta
    np.testing.assert_allclose(w.predict(model),model.predict(x),rtol=1e-12,atol=1e-10)
 def test_shortcuts_preserve_old_pointwise_predictions(self):
  from contextlib import ExitStack
  pairs=[(c_rmse_consistency,'active'),(c_sensor_repair,'corrected'),(source_baseline_recovery,'analyze'),(source_baseline_recovery,'strong_from_analysis'),(source_support_guard,'analyze')]
  old={m.__name__:legacy(m.__name__) for m,_ in pairs}
  for x in self.cases:
   actual=np.array([self.model.predict(q[None])[0] for q in x[:24]])
   with ExitStack() as stack:
    for module,name in pairs:stack.enter_context(patch.object(module,name,getattr(old[module.__name__],name)))
    expected=np.array([self.model.predict(q[None])[0] for q in x[:24]])
   np.testing.assert_array_equal(actual,expected)
 def test_calibration_references_match_real_predictor(self):
  import stage_recovery
  for x in self.cases:
   store=NativeStore({},'C')
   np.testing.assert_allclose(stage_recovery.predict(self.final,x,native=store.predict),self.final.predict(x),rtol=1e-12,atol=1e-10)
 def test_malformed_input_still_rejected(self):
  for x in (np.zeros((1,23)),np.full((1,24),np.nan)):
   with self.assertRaises(ValueError):self.model.predict(x)
if __name__=='__main__':unittest.main()
