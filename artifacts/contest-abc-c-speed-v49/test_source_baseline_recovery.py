import copy,tempfile,unittest
from pathlib import Path
import numpy as np
import source_baseline_recovery as recovery
import source_support_guard as guard
from validation_workspace import NativeC

class BaselineRecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from test_source_support_guard import SourceSupportTests
        SourceSupportTests.setUpClass();cls.x=SourceSupportTests.x;cls.y=SourceSupportTests.y
        cls.parent=copy.deepcopy(SourceSupportTests.model);cls.model=copy.deepcopy(cls.parent)
        recovery.initialize(cls.model,cls.x,cls.y)

    def test_introduction_preserves_parent_and_optimizer(self):
        np.testing.assert_array_equal(self.model.predict(self.x),self.parent.predict(self.x))
        for group in ('params','first','second'):
            for k,v in getattr(self.parent,group).items():np.testing.assert_array_equal(v,getattr(self.model,group)[k])

    def test_raw_queries_and_portable_reload(self):
        m=copy.deepcopy(self.model);m.meta['source_support_guard']['steps']+=8
        q=self.x[:30].copy();q[::2,4]+=100
        raw=guard.reference(m,q,bounded=False);target,strong=recovery.fixed_target(m,q,raw)
        self.assertTrue(strong[::2].all())
        np.testing.assert_array_equal(guard.reference(m,q),guard.apply_reference(m,(raw,target,strong)))
        p=m.predict(q)
        np.testing.assert_allclose(m.predict(q[[5,2,9,2]]),p[[5,2,9,2]],rtol=1e-12,atol=1e-10)
        np.testing.assert_allclose(np.array([m.predict(row[None,:])[0] for row in q]),p,rtol=1e-12,atol=1e-10)
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp)/'m.npz';m.save(f);loaded=type(m).load(f)
            np.testing.assert_array_equal(loaded.predict(q),p)

    def test_live_training_cache_and_frozen_recovery(self):
        import contest_submission as app
        from harness_c_v6 import worker
        m=copy.deepcopy(self.model);plan=app.plans_for('C',m)['condition_capacity'];worker.migrate(m,self.x,plan)
        data=dict(x=self.x,y=self.y,groups=None,group_membership_known=False)
        q=self.x[::7].copy();q[::2,4]+=100;workspace=NativeC(m,q,plan);ready=worker.prepare_training(m,data,plan)
        original={k:m.params[k].copy() for k in recovery.NAMES}
        for _ in range(9):
            np.testing.assert_array_equal(workspace.predict(m),m.predict(q))
            worker.fit_epoch(m,data,plan,prepared=ready)
        for k,v in original.items():np.testing.assert_array_equal(v,m.params[k])

    def test_corrupt_geometry_is_rejected(self):
        m=copy.deepcopy(self.model);m.meta['source_baseline_recovery']['bins'][0]=float('nan')
        with self.assertRaises(ValueError):m.validate()

if __name__=='__main__':unittest.main()
