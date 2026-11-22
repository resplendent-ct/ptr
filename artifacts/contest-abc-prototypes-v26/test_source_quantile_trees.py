import copy
import tempfile
import unittest
from pathlib import Path
import numpy as np
from harness_b_router_v17.model import Model
import source_quantile_trees as trees


class QuantileTreesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng=np.random.default_rng(56);cls.x=rng.normal(size=(240,34));cls.y=np.maximum(0,100+20*cls.x[:,0]+10*cls.x[:,1]**2)
        cls.parent=Model('regression',[str(i) for i in range(34)],[],cls.x,cls.y,hidden=8)
        cls.parent.fit(cls.x,cls.y,2);cls.fitted=copy.deepcopy(cls.parent);trees.initialize(cls.fitted,cls.x,cls.y,dict(strength=.25))

    def test_migration_and_isolated_numpy_prediction(self):
        m=copy.deepcopy(self.fitted);np.testing.assert_array_equal(m.predict(self.x),self.parent.predict(self.x))
        for group in ['params','first','second']:
            for k,v in getattr(self.parent,group).items():np.testing.assert_array_equal(v,getattr(m,group)[k])
        trees.advance(m)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'model.npz';m.save(p);loaded=Model.load(p)
            np.testing.assert_array_equal(loaded.predict(self.x),m.predict(self.x))
            actual=np.array([loaded.predict(x[None])[0] for x in self.x[:8]])
            np.testing.assert_allclose(actual,m.predict(self.x[:8]),atol=1e-10)

    def test_invalid_links_and_strength_fail_closed(self):
        for field,value in [('strength',.9),('roots',[1]),('intercept',float('nan'))]:
            m=copy.deepcopy(self.fitted);m.meta['source_quantile_trees'][field]=value
            with self.assertRaises(ValueError):m.validate()
        m=copy.deepcopy(self.fitted);m.meta['source_quantile_trees']['nodes'][0][1]=0
        with self.assertRaises(ValueError):m.validate()

    def test_mixture_chain_rule_and_output_units(self):
        z=np.array([-3.,-.5,.2,1.]);q=np.array([1.,.4,2.,-5.]);floor=-2.;strength=.25
        value,derivative=trees.scaled_mixture(z,q,floor,strength);epsilon=1e-6
        fd=(trees.scaled_mixture(z+epsilon,q,floor,strength)[0]-trees.scaled_mixture(z-epsilon,q,floor,strength)[0])/(2*epsilon)
        np.testing.assert_allclose(fd,derivative,atol=1e-8)
        actual=np.maximum(0,(1-strength)*np.maximum(0,z*100+200)+strength*(q*100+200))
        np.testing.assert_allclose(value*100+200,actual,atol=1e-10)

    def test_worker_resume_and_inherited_update(self):
        import contest_submission as app
        from harness_b_router_v17.worker import fit_epoch
        m=copy.deepcopy(self.fitted);plan=app.plans_for('B',m)['source_spectral_mix'];m.meta['learning_rate']=plan['learning_rate'];data=dict(x=self.x,y=self.y,groups=None,group_membership_known=False)
        old=m.params['w1'].copy();fit_epoch(m,data,plan);self.assertFalse(np.array_equal(old,m.params['w1']))
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'model.npz';m.save(p);loaded=Model.load(p)
            fit_epoch(m,data,plan);fit_epoch(loaded,data,plan)
            for group in ['params','first','second']:
                for k,v in getattr(m,group).items():np.testing.assert_array_equal(v,getattr(loaded,group)[k])

    def test_prediction_gate_derivative(self):
        base=np.array([-3.,50.,180.,300.,600.]);direct=np.array([10.,500.,300.,100.,200.]);gate=dict(floor=120.,width=240.);eps=1e-5
        value,derivative=trees.mixture(base,direct,.25,gate)
        numeric=(trees.mixture(base+eps,direct,.25,gate)[0]-trees.mixture(base-eps,direct,.25,gate)[0])/(2*eps)
        np.testing.assert_allclose(derivative,numeric,atol=1e-8)
        np.testing.assert_array_equal(value[:2],np.maximum(base[:2],0.))

if __name__=='__main__':unittest.main()
