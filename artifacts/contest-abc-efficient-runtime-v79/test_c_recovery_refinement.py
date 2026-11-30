import copy,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import c_fast_predict as fast
import c_recovery_refinement as refinement
import source_baseline_recovery as recovery
import source_support_guard as guard

class RecoveryRefinementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from test_source_robust_native import RobustNativeTests
        RobustNativeTests.setUpClass();cls.parent=copy.deepcopy(RobustNativeTests.model)
        cls.x=RobustNativeTests.x;cls.y=RobustNativeTests.y
        cls.model=copy.deepcopy(cls.parent);refinement.initialize(cls.model,cls.x,cls.y)

    def test_source_fit_preserves_inherited_state_and_is_repeatable(self):
        for group in ('params','first','second'):
            for name,old in getattr(self.parent,group).items():np.testing.assert_array_equal(old,getattr(self.model,group)[name])
        other=copy.deepcopy(self.parent);refinement.initialize(other,self.x,self.y)
        np.testing.assert_array_equal(other.params[refinement.NAME],self.model.params[refinement.NAME])
        self.assertEqual(other.meta['source_baseline_recovery'],self.model.meta['source_baseline_recovery'])
        self.assertIsNone(refinement.initialize(other,self.x,self.y))

    def test_gate_and_decrease_only_contract(self):
        m=copy.deepcopy(self.model);m.meta['source_support_guard']['steps']=20
        q=self.x[:8].copy();q[:,4]+=100
        # Controlled inherited predictor exercises both sides of the source cap.
        s=m.meta['source_support_guard'];cap=s['cap'];m.params['c_support_w2'][:]=0
        m.params['c_recovery_weights'][:]=1.
        m.params[refinement.NAME]=m.params['c_recovery_values']-20.
        for level in (.5,1.,2.):
            m.params['c_support_b2'][:]=(level*cap-s['target_mean'])/s['target_scale']
            raw=guard.reference(m,q,bounded=False);new,strong=recovery.fixed_target(m,q,raw)
            old=copy.deepcopy(m);old.meta['source_baseline_recovery'].pop('refinement');old.meta['source_baseline_recovery']['version']=2
            for group in ('params','first','second'):getattr(old,group).pop(refinement.NAME)
            old.meta['parameter_count']=sum(v.size for v in old.params.values());old.validate()
            expected,_=recovery.fixed_target(old,q,raw)
            if level<1:np.testing.assert_array_equal(new,expected)
            else:
                self.assertTrue(np.all(new<=expected));self.assertTrue(np.any(new<strong*expected))
            with patch.object(fast,'_run',None):ordinary=m.predict(q)
            np.testing.assert_allclose(m.predict(q),ordinary,rtol=1e-11,atol=1e-10)
            np.testing.assert_allclose(m.predict(q[[5,1,5,0]]),ordinary[[5,1,5,0]],rtol=1e-11,atol=1e-10)

    def test_portable_storage_and_corruption(self):
        m=copy.deepcopy(self.model);m.meta['source_support_guard']['steps']=20
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'model.npz';m.save(path);loaded=type(m).load(path)
            for name in m.params:np.testing.assert_array_equal(m.params[name],loaded.params[name])
            np.testing.assert_array_equal(m.predict(self.x),loaded.predict(self.x))
        for key,value in [('source_sha256','x'*64),('rows',-1),('rows_per_kind',12001),('gate','always'),('direction','both')]:
            bad=copy.deepcopy(m);bad.meta['source_baseline_recovery']['refinement'][key]=value
            with self.assertRaises(ValueError):bad.validate()
        bad=copy.deepcopy(m);bad.params[refinement.NAME][0]=np.nan
        with self.assertRaises(ValueError):bad.validate()

if __name__=='__main__':unittest.main()
