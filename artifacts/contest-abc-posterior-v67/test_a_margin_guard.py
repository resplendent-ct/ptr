import copy,tempfile,unittest
from pathlib import Path
import numpy as np
import a_margin_guard as guard

class RatioGuardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import contest_submission as app
        root=Path(__file__).resolve().parents[2]
        cls.model=app.backend('A').load(root/'output/a_recovery_v51_20261128/control/batch-7/checkpoint.npz')
        cls.x=np.ones((600,128))*2
    def test_initial_identity_modified_branch_fallback_and_reload(self):
        m=copy.deepcopy(self.model);q=self.x[:6].copy();q[::2,1]=-3
        expected=m.predict(q);guard.initialize(m,self.x)
        np.testing.assert_allclose(m.predict(q),expected,rtol=1e-12,atol=1e-12)
        m.params['margin_static_bias']+=np.arange(6)*3
        actual=m.predict(q);np.testing.assert_allclose(actual[::2],expected[::2],rtol=1e-12,atol=1e-12)
        self.assertGreater(float(abs(actual[1::2]-expected[1::2]).max()),1e-8)
        np.testing.assert_allclose(m.predict(q[[4,1,4,3]]),actual[[4,1,4,3]],rtol=1e-12,atol=1e-12)
        np.testing.assert_allclose(np.concatenate([m.predict(row[None,:]) for row in q]),actual,rtol=1e-12,atol=1e-12)
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'model.npz';m.save(p);loaded=type(m).load(p)
            np.testing.assert_allclose(loaded.predict(q),actual,rtol=1e-12,atol=1e-12)
        self.assertLess(guard.effective_count(m),100000)
    def test_source_sign_and_frozen_shared_head_validation(self):
        m=copy.deepcopy(self.model);x=self.x.copy();x[0,1]=-1;guard.initialize(m,x)
        self.assertNotIn(1,m.meta[guard.KEY]['positive_indices'])
        for field,value in [('positive_indices',[0]),('source_positive_min',[-1]*15)]:
            bad=copy.deepcopy(m);bad.meta[guard.KEY][field]=value
            with self.assertRaises(ValueError):bad.validate()
        m.params['pairbank_coef'].flat[0]+=.01
        with self.assertRaisesRegex(ValueError,'Frozen source head'):m.validate()
    def test_shared_geometry_is_compact_and_old_prefix_survives_growth(self):
        from gas_margin_heads import extend_source_dictionary
        import json
        m=copy.deepcopy(self.model);guard.initialize(m,self.x)
        self.assertLess(len(json.dumps(m.meta[guard.KEY]['reference']['meta'])),100000)
        x=self.x[:4].copy();x[::2,1]=-1;before=m.predict(x)
        extend_source_dictionary(m,self.x*3,maximum=1024,max_new=2)
        np.testing.assert_allclose(m.predict(x),before,rtol=1e-12,atol=1e-12)
        m.meta['gas_pair']['centers'][0][0]+=.01
        with self.assertRaisesRegex(ValueError,'Frozen source metadata'):m.validate()

if __name__=='__main__':unittest.main()
