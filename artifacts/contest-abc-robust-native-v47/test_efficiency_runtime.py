import copy,unittest
from unittest.mock import patch
from input_schema import flatten,expected_values,_reader

class InputEfficiencyTests(unittest.TestCase):
 def test_nested_values_preserve_original_order_and_reordered_keys(self):
  sample={'z':[{'a':1.2},3.], 'a':{'b':5,'a':-2.}}
  paths,values=flatten(sample)
  self.assertEqual(expected_values(sample,paths),values)
  self.assertEqual(expected_values(dict(reversed(list(sample.items()))),paths),values)
  sample['a']['b']=7
  self.assertEqual(expected_values(sample,paths),flatten(sample)[1])
 def test_numeric_field_rename_or_extra_is_rejected(self):
  p,_=flatten({'x':[1.,2.]})
  for value in ({'z':[1.,2.]},{'x':[1.,2.,3.]},{'x':[1.,2.],'extra':1.}):
   with self.assertRaises(ValueError):expected_values(value,p)
 def test_invalid_leaf_and_forbidden_empty_field_rejected(self):
  p,_=flatten({'x':1.})
  for value in (True,None,float('nan'),float('inf'),'1'):
   with self.assertRaises(ValueError):expected_values({'x':value},p)
  with self.assertRaises(ValueError):expected_values({'x':1.,'true_rul':{}},p)
 def test_empty_containers_keep_original_semantics(self):
  p,v=flatten({'x':1.})
  self.assertEqual(expected_values({'x':1.,'unused':[]},p),v)
 def test_compiled_matching_shape_does_not_encode_paths_again(self):
  p,v=flatten({'x':[1.,2.]});expected_values({'x':[1.,2.]},p)
  with patch('input_schema.json.dumps',side_effect=AssertionError('repeated JSON schema work')):
   self.assertEqual(expected_values({'x':[3.,4.]},p),[3.,4.])
 def test_schema_cache_is_bounded_and_has_no_values(self):
  for i in range(40):
   p,_=flatten({str(i):1.});expected_values({str(i):2.},p)
  self.assertLessEqual(_reader.cache_info().currsize,16)


class RequestReuseTests(unittest.TestCase):
 def test_host_selection_is_resolved_once_and_reopened_on_path_change(self):
  import os
  from pathlib import Path
  from types import SimpleNamespace
  import numpy as np
  import contest_submission as app
  model=SimpleNamespace(meta={'paths':flatten({'x':1.})[0],'task':'regression'},predict=lambda x:x[:,0])
  sample=SimpleNamespace(dataset_key='B',task='regression',inputs={'x':2.})
  app.prediction_model.cache_clear()
  try:
   with patch('contest_submission.prediction_checkpoint',return_value=Path('/one/checkpoint.npz')) as resolve,patch('contest_submission.cached_model',return_value=model):
    with patch.dict(os.environ,{'CONTEST_ARTIFACT_PATH':'/one/checkpoint.npz'}):
     self.assertEqual(app.predict(sample,'/model'),{'value':2.})
     sample.inputs={'x':3.};self.assertEqual(app.predict(sample,'/model'),{'value':3.})
     self.assertEqual(resolve.call_count,1)
    with patch.dict(os.environ,{'CONTEST_ARTIFACT_PATH':'/two/checkpoint.npz'}):app.predict(sample,'/model')
    self.assertEqual(resolve.call_count,2)
  finally:app.prediction_model.cache_clear()
 def test_normalized_values_are_shared_only_within_one_prediction(self):
  import numpy as np
  from harness_b_router_v17.model import Model
  rng=np.random.default_rng(5);x=rng.normal(size=(24,34));y=rng.uniform(1,10,24)
  model=Model('regression',[str(i) for i in range(34)],[],x,y,hidden=4)
  model.meta.update(source_quantile_trees={'test':True},source_spectral_mix={'test':True})
  observed=[]
  def combine(m,raw,base,normalized=None):observed.append(normalized);return base
  with patch.object(model,'normalized',wraps=model.normalized) as norm,patch('source_quantile_trees.combine',side_effect=combine),patch('source_spectral_mix.combine',side_effect=combine):
   model.predict(x);self.assertEqual(norm.call_count,1);self.assertIs(observed[0],observed[1])
   model.mean[0]+=1.;model.predict(x);self.assertEqual(norm.call_count,2);self.assertFalse(np.array_equal(observed[0],observed[2]))

if __name__=='__main__':unittest.main()
