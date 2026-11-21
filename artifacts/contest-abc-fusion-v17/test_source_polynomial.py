import copy
import tempfile
import unittest
from pathlib import Path
import numpy as np
from harness_b_router_v17.model import Model
import source_polynomial as poly


class SourcePolynomialTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(56)
        self.x=rng.normal(size=(128,34));self.y=100+10*self.x[:,0]**2+3*self.x[:,1]
        self.m=Model('regression',[str(i) for i in range(34)],[],self.x,self.y,hidden=8)
        self.m.fit(self.x,self.y,2)

    def init(self):
        poly.initialize(self.m,self.x,self.y,dict(count=10,alpha=10,strength=.1))

    def test_zero_migration_inherited_optimizer_and_resume(self):
        old=copy.deepcopy(self.m);self.init()
        np.testing.assert_array_equal(self.m.predict(self.x),old.predict(self.x))
        for name in ('params','first','second'):
            for key,v in getattr(old,name).items():np.testing.assert_array_equal(v,getattr(self.m,name)[key])
        poly.fit_epoch(self.m,self.x,self.y)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'m.npz';self.m.save(p);loaded=Model.load(p)
            np.testing.assert_array_equal(loaded.predict(self.x),self.m.predict(self.x))
            poly.initialize(loaded,self.x[:64],self.y[:64],dict(count=4))
            poly.fit_epoch(loaded,self.x,self.y);poly.fit_epoch(self.m,self.x,self.y)
            np.testing.assert_array_equal(loaded.params['poly_w'],self.m.params['poly_w'])

    def test_ridge_equivalence_and_permutation(self):
        self.init()
        for _ in range(40):poly.fit_epoch(self.m,self.x,self.y)
        phi=poly.features(self.m,self.x);t=(self.y-self.m.meta['target_mean'])/self.m.meta['target_scale']
        eye=np.eye(phi.shape[1])*10;eye[-1,-1]=0
        expected=np.linalg.solve(phi.T@phi+eye,phi.T@t)
        np.testing.assert_allclose(self.m.params['poly_w'][:,0],expected,atol=1e-10)
        np.testing.assert_allclose(self.m.predict(self.x[::-1])[::-1],self.m.predict(self.x),atol=1e-10)

    def test_corrupt_state_rejected(self):
        self.init();self.m.meta['source_polynomial']['scale'][0]=0
        with self.assertRaises(ValueError):self.m.validate()

    def test_source_label_training_changes_fresh_head(self):
        self.init();a=copy.deepcopy(self.m);b=copy.deepcopy(self.m)
        poly.fit_epoch(a,self.x,self.y);poly.fit_epoch(b,self.x,self.y[::-1].copy())
        self.assertGreater(np.max(abs(a.params['poly_w']-b.params['poly_w'])),.01)

    def test_residual_matches_regularized_source_error(self):
        base=self.m.predict(self.x)
        poly.initialize(self.m,self.x,self.y,dict(count=10,alpha=10,strength=1.,mode='residual'))
        np.testing.assert_array_equal(self.m.predict(self.x),base)
        for _ in range(40):poly.fit_epoch(self.m,self.x,self.y)
        phi=poly.features(self.m,self.x);eye=np.eye(phi.shape[1])*10;eye[-1,-1]=0
        expected=np.linalg.solve(phi.T@phi+eye,phi.T@(self.y-base))
        np.testing.assert_allclose(self.m.predict(self.x),np.maximum(0,base+phi@expected),atol=1e-8)

    def test_changed_source_object_rebuilds_cache(self):
        self.init();poly.fit_epoch(self.m,self.x,self.y)
        x2=self.x.copy();y2=self.y+10
        clone=copy.deepcopy(self.m);poly.fit_epoch(self.m,x2,y2)
        if hasattr(clone,'_polynomial_cache'):del clone._polynomial_cache
        poly.fit_epoch(clone,x2,y2)
        np.testing.assert_array_equal(self.m.params['poly_w'],clone.params['poly_w'])

    def test_worker_split_resume_preserves_exact_next_update(self):
        import contest_submission as app
        from harness_b_router_v17.worker import fit_epoch
        poly.initialize(self.m,self.x,self.y,dict(count=10,alpha=10,strength=1.,mode='residual'))
        plan=app.plans_for('B',self.m)['clean_polish']
        data=dict(x=self.x,y=self.y,groups=None,group_membership_known=False)
        self.m.meta['learning_rate']=plan['learning_rate']
        fit_epoch(self.m,data,plan)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'model.npz';self.m.save(path);loaded=Model.load(path)
            fit_epoch(self.m,data,plan);fit_epoch(loaded,data,plan)
            for group in ('params','first','second'):
                for k,v in getattr(self.m,group).items():np.testing.assert_array_equal(v,getattr(loaded,group)[k])

    def test_invalid_residual_mode_is_rejected(self):
        self.init();self.m.meta['source_polynomial']['mode']='unknown'
        with self.assertRaises(ValueError):self.m.validate()

if __name__=='__main__':unittest.main()
