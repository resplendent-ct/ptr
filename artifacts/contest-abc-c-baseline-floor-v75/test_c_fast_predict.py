import copy,unittest
from unittest.mock import patch
import numpy as np
import c_fast_predict as fast

@unittest.skipIf(fast._run is None,'Build the optional C numeric library first')
class FastCContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from test_source_robust_native import RobustNativeTests
        RobustNativeTests.setUpClass();cls.model=RobustNativeTests.model;cls.x=RobustNativeTests.x

    def check(self,model,x):
        with patch.object(fast,'_run',None):expected=model.predict(x)
        actual=model.predict(x)
        np.testing.assert_allclose(actual,expected,rtol=1e-11,atol=1e-10)
        return actual

    def test_ramps_mixed_support_reordering_and_duplicates(self):
        m=copy.deepcopy(self.model);x=self.x[:8].copy();x[::2,4]+=100
        for age in (0,1,4,8,20):
            m.meta['source_support_guard']['steps']=age
            expected=self.check(m,x)
            np.testing.assert_allclose(m.predict(x[[7,1,7,2]]),expected[[7,1,7,2]],rtol=1e-11,atol=1e-10)
            np.testing.assert_allclose(np.r_[*[m.predict(row[None,:]) for row in x]],expected,rtol=1e-11,atol=1e-10)

    def test_live_arrays_replacements_geometry_validation_and_copy(self):
        m=copy.deepcopy(self.model);m.meta['source_support_guard']['steps']=8;x=self.x[:8].copy()
        self.check(m,x)
        m.params['w2']+=.1;self.check(m,x)
        m.params['c_native_values']+=.5;self.check(m,x)
        m.params['w1']=m.params['w1'].copy()+.01;self.check(m,x)
        m.meta['source_robust_native']['forest']['nodes'][0][3]+=.5;m.validate();self.check(m,x)
        other=copy.deepcopy(m);self.assertIsNone(other._c_fast_context);self.check(other,x)

    def test_shallow_reference_cache_is_shared_and_bounded(self):
        m=copy.deepcopy(self.model);m.meta['source_support_guard']['steps']=8;fast.ensure_store(m)
        for i in range(12):
            branch=copy.copy(m);branch.params=dict(m.params);branch.params['w2']=m.params['w2']+i*.01
            self.check(branch,self.x[:1])
        self.assertLessEqual(len(m._c_fast_context.entries),8)
        self.assertEqual(len(m._c_fast_context.entries),8)

    def test_nonfinite_and_wrong_shape_rejected(self):
        m=copy.deepcopy(self.model);x=self.x[:1].copy();x[0,0]=np.nan
        with self.assertRaises(ValueError):m.predict(x)
        with self.assertRaises(ValueError):m.predict(x[:,:-1])

    def test_noncontiguous_live_weights_use_fallback(self):
        m=copy.deepcopy(self.model);m.meta['source_support_guard']['steps']=8
        m.params['w1']=np.asfortranarray(m.params['w1'])
        self.assertFalse(m.params['w1'].flags.c_contiguous)
        self.assertIsNone(fast.predict(m,self.x[:1]))
        self.check(m,self.x[:1]);m.params['w1']+=.03;self.check(m,self.x[:1])

    def test_missing_optional_library_uses_ordinary_predictor(self):
        m=copy.deepcopy(self.model);m.meta['source_support_guard']['steps']=8
        expected=m.predict(self.x[:1])
        with patch.object(fast,'_run',None):
            np.testing.assert_allclose(m.predict(self.x[:1]),expected,rtol=1e-11,atol=1e-10)

if __name__=='__main__':unittest.main()
