import copy
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import contest_submission as app
from harness_c_v6.model import Model
from harness_c_v6.worker import migrate,fit_epoch
import source_compensation as comp


class CompensationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng=np.random.default_rng(42);cls.x=rng.normal(size=(240,24));cls.y=np.maximum(0.,100+20*cls.x[:,4]+5*cls.x[:,6]**2)
        paths=[json.dumps([['dict','sensors'],['list',i]]) for i in range(21)]+[json.dumps([['dict','settings'],['list',i]]) for i in range(3)]
        cls.parent=Model('regression',paths,[],cls.x,cls.y,hidden=128)
        plan=app.plans_for('C',cls.parent)['clean_polish'];migrate(cls.parent,cls.x,plan)
        cls.new=copy.deepcopy(cls.parent);comp.initialize(cls.new,cls.x,cls.y,dict(leaves=31,strength=.1))

    def test_initial_identity_reference_and_resumability(self):
        m=copy.deepcopy(self.new);np.testing.assert_array_equal(m.predict(self.x),self.parent.predict(self.x))
        np.testing.assert_allclose(comp.reference(m,m.normalized(self.x)),self.parent.predict(self.x),atol=1e-12)
        for group in ('params','first','second'):
            for key,v in getattr(self.parent,group).items():np.testing.assert_array_equal(v,getattr(m,group)[key])
        plan=app.plans_for('C',m)['clean_polish'];plan.update(noise=0.,dropout=0.,learning_rate=1e-7)
        data=dict(x=self.x,y=self.y,groups=None,group_membership_known=False)
        fit_epoch(m,data,plan);self.assertFalse(np.array_equal(m.params['w1'],self.parent.params['w1']))
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'c.npz';m.save(path);n=Model.load(path)
            np.testing.assert_array_equal(m.predict(self.x),n.predict(self.x));fit_epoch(m,data,plan);fit_epoch(n,data,plan)
            for group in ('params','first','second'):
                for key,v in getattr(m,group).items():np.testing.assert_array_equal(v,getattr(n,group)[key])
            np.testing.assert_allclose(m.predict(self.x[:3]),np.array([m.predict(x[None])[0] for x in self.x[:3]]),atol=1e-12)

    def test_mixture_derivative_and_bounded_correction(self):
        base=np.array([-5.,1.,10.,100.]);res=np.array([2.,50.,-30.,1.]);direct=np.array([10.,2.,100.,1.]);eps=1e-5
        value,d=comp.mixture(base,res,direct,.1,10.)
        fd=(comp.mixture(base+eps,res,direct,.1,10.)[0]-comp.mixture(base-eps,res,direct,.1,10.)[0])/(2*eps)
        np.testing.assert_allclose(fd,d,atol=1e-8);self.assertTrue(np.all(abs(value-np.maximum(0,base))<=2.+1e-12))

    def test_batch_cache_mutations_eviction_and_live_backbone(self):
        from unittest.mock import patch
        m=copy.deepcopy(self.new);x=np.tile(self.x,(2,1));comp.advance(m)
        with patch.object(comp,'outputs',wraps=comp.outputs) as called:
            first=comp.training_outputs(m,x);comp.training_outputs(m,x.copy())
            self.assertEqual(called.call_count,1)
            m.params['w1']+=.01;comp.advance(m);comp.training_outputs(m,x)
            self.assertEqual(called.call_count,1)
            for mutate in (lambda: m.params['comp_ref_b2'].__iadd__(.1),
                           lambda: m.params['comp_direct_values'].__iadd__(.2),
                           lambda: m.meta.update(target_mean=m.meta['target_mean']+1),
                           lambda: x.__iadd__(.1)):
                mutate();got=comp.training_outputs(m,x)
                for a,b in zip(got,comp.outputs(m,x)):np.testing.assert_array_equal(a,b)
            comp.training_outputs(m,x+2);comp.training_outputs(m,x+3)
            self.assertLessEqual(len(m._compensation_batches),2)
            self.assertLessEqual(sum(v.nbytes for pair in m._compensation_batches.values() for v in pair),8*1024*1024)
            before=called.call_count;comp.training_outputs(m,x[:1]);comp.training_outputs(m,x[:1])
            self.assertEqual(called.call_count,before+2)

    def test_invalid_state_rejected(self):
        for field,value in [('strength',.3),('cap',float('nan')),('steps',-1)]:
            m=copy.deepcopy(self.new);m.meta['source_compensation'][field]=value
            with self.assertRaises(ValueError):m.validate()


if __name__=='__main__':unittest.main()
