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

if __name__=='__main__':unittest.main()
