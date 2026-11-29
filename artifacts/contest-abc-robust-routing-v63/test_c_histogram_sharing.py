import unittest
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
import sklearn.ensemble._hist_gradient_boosting.grower as grower
from c_histogram_sharing import shared_histograms,unweighted_thresholds

class HistogramSharingTests(unittest.TestCase):
 def test_forest_is_exact_with_duplicate_and_constant_features(self):
  rng=np.random.default_rng(4949);a=rng.normal(size=(2048,6));x=np.c_[a,a[:,[2,4]],np.zeros((len(a),2))];y=a[:,0]*a[:,1]+rng.normal(size=len(a))
  options=dict(max_iter=12,max_leaf_nodes=9,max_bins=31,max_features=.75,random_state=81,early_stopping=False)
  original=grower.HistogramBuilder;first=HistGradientBoostingRegressor(**options).fit(x,y)
  with shared_histograms():second=HistGradientBoostingRegressor(**options).fit(x,y)
  self.assertIs(grower.HistogramBuilder,original)
  for a,b in zip(first._predictors,second._predictors):np.testing.assert_array_equal(a[0].nodes,b[0].nodes)
  np.testing.assert_array_equal(first.predict(x),second.predict(x))
 def test_thresholds_match_for_finite_and_fallback_inputs(self):
  from sklearn.ensemble._hist_gradient_boosting.binning import _find_binning_thresholds
  rng=np.random.default_rng(49)
  columns=[rng.normal(size=4096),np.repeat([-2.,-0.,0.,1.,9.],300),np.ones(100),np.array([1.,np.nan,np.inf,-np.inf,2.])]
  for x in columns:
   for bins in (2,3,31,63,255):
    for weights in (None,rng.uniform(.1,2,size=len(x))):
     expected=_find_binning_thresholds(x,bins,sample_weight=weights)
     actual=unweighted_thresholds(x,bins,_find_binning_thresholds,sample_weight=weights)
     np.testing.assert_array_equal(actual,expected)
 def test_scope_restores_original_builder_on_failure(self):
  original=grower.HistogramBuilder
  with self.assertRaises(RuntimeError):
   with shared_histograms():raise RuntimeError('expected')
  self.assertIs(grower.HistogramBuilder,original)

if __name__=='__main__':unittest.main()
