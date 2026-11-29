import copy,unittest
from unittest.mock import patch
import numpy as np
import c_source_refinement as refinement
import c_fast_predict as fast
import source_robust_native as native
from source_support_guard import reference

class SourceRefinementTests(unittest.TestCase):
 def test_chunked_backbone_preserves_full_and_partial_blocks(self):
  rng=np.random.default_rng(4949)
  for count in (4095,4096,4097,12033,65537):
   x=rng.normal(size=(count,len(self.model.mean)))
   # Linux BLAS can choose a different reduction for a one-row tail.
   np.testing.assert_allclose(self.model.backbone_logits(x),self.model.forward(x)[1],rtol=1e-14,atol=1e-14)
 def test_inplace_source_permutation_matches_indexing(self):
  rng=np.random.default_rng(4949)
  for rows in (1,2,17,1009,65537):
   x=rng.normal(size=(rows,74));y=rng.normal(size=rows);order=rng.permutation(rows);expected_x=x[order];expected_y=y[order]
   actual_x,actual_y=refinement.shuffle_source_rows(x,y,order)
   np.testing.assert_array_equal(actual_x,expected_x);np.testing.assert_array_equal(actual_y,expected_y)
  x=rng.normal(size=(33,74));y=rng.normal(size=33);order=rng.permutation(33)
  with patch.object(fast,'_library',None):
   actual_x,actual_y=refinement.shuffle_source_rows(x,y,order)
  np.testing.assert_array_equal(actual_x,x[order]);np.testing.assert_array_equal(actual_y,y[order])
 @classmethod
 def setUpClass(cls):
  from test_source_robust_native import RobustNativeTests
  RobustNativeTests.setUpClass();cls.model=copy.deepcopy(RobustNativeTests.model);cls.model.meta['source_support_guard']['steps']+=8
  cls.x=RobustNativeTests.x;raw=reference(cls.model,cls.x,bounded=False)
  cls.source=refinement.prepare(cls.model,cls.x,native.features(cls.model,cls.x,raw),RobustNativeTests.y-raw)
 def test_native_and_fallback_updates_are_exact_and_optimizer_is_preserved(self):
  a=copy.deepcopy(self.model);b=copy.deepcopy(a)
  with patch.object(fast,'_library',None):refinement.refine(a,self.source)
  refinement.refine(b,self.source)
  for k in a.params:np.testing.assert_array_equal(a.params[k],b.params[k])
  for group in ('first','second'):
   for k,v in getattr(self.model,group).items():np.testing.assert_array_equal(v,getattr(b,group)[k])
  for k in ('w1','b1','w2','b2'):np.testing.assert_array_equal(self.model.params[k],b.params[k])
  self.assertEqual(a.meta,b.meta)
  self.assertFalse(np.array_equal(self.model.params['c_native_values'],b.params['c_native_values']))
 def test_fit_proof_is_deterministic_and_invalid_metadata_is_rejected(self):
  a=copy.deepcopy(self.model);refinement.refine(a,self.source)
  self.assertEqual(a.meta['source_robust_native']['refinement']['source_sha256'],self.source['sha256'])
  for k,value in [('rows',0),('passes',True),('source_sha256','x'),('loss','other')]:
   b=copy.deepcopy(a);b.meta['source_robust_native']['refinement'][k]=value
   with self.assertRaises(ValueError):b.validate()
  with self.assertRaises(ValueError):refinement.refine(a,self.source)
 def test_immature_mixture_is_rejected(self):
  a=copy.deepcopy(self.model);a.meta['source_support_guard']['steps']=0
  with self.assertRaises(ValueError):refinement.refine(a,self.source)
 def test_large_forest_batch_has_exact_traversal(self):
  from source_quantile_trees import predict_values
  m=copy.deepcopy(self.model);raw=reference(m,self.x,bounded=False);x=np.tile(native.features(m,self.x,raw),(20,1))[:12000]
  self.assertGreaterEqual(len(x),10000)
  for delta in (0.,.125):
   m.params['c_native_values']+=delta
   expected=predict_values(x,m.meta['source_robust_native']['forest'],m.params['c_native_values'])
   actual=fast.forest_predict(m,x,'native')
   if actual is None:self.skipTest('Optional compiled library unavailable')
   np.testing.assert_array_equal(actual,expected)

if __name__=='__main__':unittest.main()
