import copy,tempfile,unittest
from pathlib import Path
import numpy as np
import source_robust_native as native
import source_baseline_recovery as recovery
from validation_workspace import NativeC

class RobustNativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from test_source_support_guard import SourceSupportTests
        import contest_submission as app
        from harness_c_v6 import worker
        SourceSupportTests.setUpClass();cls.x=SourceSupportTests.x;cls.y=SourceSupportTests.y
        cls.model=copy.deepcopy(SourceSupportTests.model);recovery.initialize(cls.model,cls.x,cls.y)
        cls.plan=app.plans_for('C',cls.model)['condition_capacity'];worker.migrate(cls.model,cls.x,cls.plan)
        cls.parent=copy.deepcopy(cls.model)
        native.initialize(cls.model,cls.x,cls.y,dict(trees=4,leaves=7,views=4))

    def test_initial_identity_reload_and_independent_queries(self):
        np.testing.assert_array_equal(self.model.predict(self.x),self.parent.predict(self.x))
        m=copy.deepcopy(self.model);m.meta['source_support_guard']['steps']+=8
        q=self.x[:30].copy();q[::2,4]+=100;p=m.predict(q)
        self.assertTrue(np.all(native.forecast(m,q)<=m.meta['source_support_guard']['cap']))
        np.testing.assert_allclose(m.predict(q[[5,2,9,2]]),p[[5,2,9,2]],rtol=1e-12,atol=1e-10)
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp)/'m.npz';m.save(f);loaded=type(m).load(f)
            np.testing.assert_array_equal(loaded.predict(q),p)

    def test_cached_training_is_exact_and_fixed_heads_stay_frozen(self):
        from harness_c_v6 import worker
        a=copy.deepcopy(self.model);b=copy.deepcopy(a)
        d=dict(x=self.x,y=self.y,groups=None,group_membership_known=False)
        q=self.x[::7].copy();q[::2,4]+=100
        workspace=NativeC(b,q,self.plan);ready=worker.prepare_training(b,d,self.plan)
        before={k:a.params[k].copy() for k in native.NAMES+recovery.NAMES};backbone=a.params['w1'].copy()
        for _ in range(9):
            np.testing.assert_array_equal(workspace.predict(b),b.predict(q))
            worker.fit_epoch(a,d,self.plan);worker.fit_epoch(b,d,self.plan,prepared=ready)
            for k in a.params:np.testing.assert_array_equal(a.params[k],b.params[k])
        for k,v in before.items():np.testing.assert_array_equal(v,b.params[k])
        self.assertFalse(np.array_equal(backbone,b.params['w1']))

    def test_corrupt_schema_rejected(self):
        for field,value in [('curriculum_sha256','invalid'),('maximum',float('nan')),('start_steps',1000)]:
            m=copy.deepcopy(self.model);m.meta['source_robust_native'][field]=value
            with self.assertRaises(ValueError):m.validate()

    def test_continuation_does_not_reintroduce_compensation(self):
        import contest_submission as app
        plans=app.plans_for('C',self.model)
        self.assertNotIn('source_compensation',plans)
        self.assertTrue(all(p['max_epochs']<=12 for p in plans.values()))

    def test_prediction_package_manifest_matches_files(self):
        import contest_submission as app
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.model.save(root/'checkpoint.npz')
            artifact=app.package_candidate('C',root/'checkpoint.npz',root/'candidate')
            self.assertIn('c_native_source_views.json',artifact['code_paths'])
            self.assertEqual(len(artifact['code_paths']),len(set(artifact['code_paths'])))

    def test_strong_anomalies_skip_unused_native_forest(self):
        from unittest.mock import patch
        import source_support_guard as guard
        m=copy.deepcopy(self.model);m.meta['source_support_guard']['steps']+=8
        q=self.x[:30].copy();q[:,4]+=100
        self.assertTrue(recovery.analyze(m,q)[-1].all())
        expected=m.predict(q)
        with patch.object(native,'forecast',side_effect=AssertionError('Unused branch executed')):
            np.testing.assert_array_equal(m.predict(q),expected)

    def test_fixed_head_cache_detects_input_weight_and_geometry_changes(self):
        import source_support_guard as guard
        import source_quantile_trees as trees
        m=copy.deepcopy(self.model);q=self.x.copy()
        first=native.forecast(m,q)
        self.assertIs(first,native.forecast(m,q))
        for change in ('input','weight','geometry','cap'):
            if change=='input':q[:,4]+=.03
            elif change=='weight':m.params['c_native_values']+=.25
            elif change=='geometry':m.meta['source_robust_native']['forest']['nodes'][0][3]+=1.
            else:m.meta['source_support_guard']['cap']*=.9
            raw=guard.reference(m,q,bounded=False)
            actual=native.forecast(m,q,raw)
            expected=np.clip(raw+trees.predict_values(native.features(m,q,raw),m.meta['source_robust_native']['forest'],m.params['c_native_values']),0.,m.meta['source_support_guard']['cap'])
            np.testing.assert_array_equal(actual,expected)
        for i in range(12):native.forecast(m,q+i*.001)
        self.assertLessEqual(len(m._native_batches),8)
        self.assertLessEqual(sum(v.nbytes for v in m._native_batches.values()),8*1024*1024)

if __name__=='__main__':unittest.main()
