"""Exact behavioral parity for supported and unsupported denoising queries."""
import importlib.util,json,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import contest_submission as app
ROOT=Path(__file__).resolve().parents[2]
def legacy(name):
 p=ROOT/'artifacts/contest-abc-noise-residual-v65'/f'{name}.py';spec=importlib.util.spec_from_file_location('v65_'+name,p);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod
class NoiseRuntimeReuseTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.models={};cls.inputs={}
  for key in 'BC':
   f=ROOT/('output/rule_recovery_v64_20261129/sdk-rule-recovery-v64-B-linux-speed' if key=='B' else 'output/noise_residual_v65_20261129/sdk-noise-residual-v65-C-linux-release');r=json.loads((f/'report.json').read_text());m=app.backend(key).load(ROOT/r['rounds'][-1]['checkpoint']);cls.models[key]=m
   cls.inputs[key]=[app.rows_data((json.loads(l) for l in (f/s/'validation.jsonl').read_text().splitlines()[::71]),m)['x'] for s in ('clean','noise','shift','other')]
 def test_b_denoiser_matches_legacy_and_reuses_plain_prediction(self):
  import source_denoising as dn,stage_recovery as sr
  old=legacy('source_denoising');m=self.models['B'];ref=sr.reference_without_expert(m,m.meta['input_alignment'])
  for x in self.inputs['B']:
   p=ref._predict_native(x);expected=old.combine(m,x,p)
   np.testing.assert_array_equal(dn.combine(m,x,p),expected)
   np.testing.assert_array_equal(dn.combine(m,x,p,raw=p),expected)
 def test_b_unsupported_input_skips_predictors(self):
  import source_denoising as dn
  m=self.models['B'];x=self.inputs['B'][0];p=np.arange(len(x),dtype=float)
  self.assertFalse(dn.noise_support(m,x,dn.state_of(m)).any())
  with patch('source_denoising.transform',side_effect=AssertionError('unnecessary transform')):
   np.testing.assert_array_equal(dn.combine(m,x,p),p)
 def test_c_noise_features_match_complete_distance_analysis(self):
  import c_noise_adapter as ca
  old=legacy('c_noise_adapter');m=self.models['C'];state=m.meta['input_alignment']['inactive_adapter']
  for x in self.inputs['C']:
   a=ca.inputs(m,x,state);b=old.inputs(m,x,state)
   for new,expected in zip(a,b):np.testing.assert_array_equal(new,expected)
if __name__=='__main__':unittest.main()
