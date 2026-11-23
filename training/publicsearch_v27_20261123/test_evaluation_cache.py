import copy,unittest
import run as study
import test_source_compensation as fixtures
from evaluation_cache import frozen_compensation_cache
import source_compensation as comp
import numpy as np

class ExactCacheTests(unittest.TestCase):
    def test_exact_outputs_mutation_invalidation_and_restore(self):
        fixtures.CompensationTests.setUpClass();m=copy.deepcopy(fixtures.CompensationTests.new);x=fixtures.CompensationTests.x[:8]
        comp.advance(m);original=comp.outputs;expected=m.predict(x)
        with frozen_compensation_cache() as stats:
            np.testing.assert_array_equal(m.predict(x),expected)
            np.testing.assert_array_equal(m.predict(x),expected);self.assertEqual(stats['hits'],1)
            np.testing.assert_allclose(m.predict(x[::-1]),expected[::-1],rtol=1e-12,atol=1e-12)
            m.params['comp_direct_values']=m.params['comp_direct_values']+.1
            comp.outputs(m,x);self.assertEqual(stats['misses'],3)
            a=comp.outputs(m,x);b=original(m,x)
            for left,right in zip(a,b):np.testing.assert_array_equal(left,right)
        self.assertIs(comp.outputs,original)

if __name__=='__main__':unittest.main(verbosity=2)
