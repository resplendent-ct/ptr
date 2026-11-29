import copy
import tempfile
import unittest
from pathlib import Path
import numpy as np
from trial_a.model import Model
import gas_conditional_drift as drift
from gas_pair import softmax


class ConditionalDriftTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng=np.random.default_rng(81);cls.x=np.exp(rng.normal(size=(96,128)));cls.y=np.arange(96)%6
        cls.m=Model('classification',[str(i) for i in range(128)],['Ethanol','Ethylene','Ammonia','Acetaldehyde','Acetone','Toluene'],cls.x,cls.y,hidden=8)
        cls.m.fit(cls.x,cls.y,1);cls.new=copy.deepcopy(cls.m);drift.initialize(cls.new,cls.x,cls.y,dict(strength=.9))

    def test_zero_effect_inherited_state_and_save_reload(self):
        m=copy.deepcopy(self.new);np.testing.assert_array_equal(m.predict(self.x),self.m.predict(self.x))
        for group in ('params','first','second'):
            for key,v in getattr(self.m,group).items():np.testing.assert_array_equal(v,getattr(m,group)[key])
        for _ in range(8):drift.advance(m)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'a.npz';m.save(p);n=Model.load(p)
            np.testing.assert_array_equal(m.predict(self.x),n.predict(self.x))
            np.testing.assert_allclose(n.predict(self.x[:8]),np.vstack([n.predict(x[None]) for x in self.x[:8]]),atol=1e-12)

    def test_transfer_gradient_and_probability_mass(self):
        rng=np.random.default_rng(83);logits=rng.normal(size=(9,6))*.1;logits[:,0]+=3;y=np.arange(9)%6;labels=np.full(9,3);w=np.array([1.,1.5,.8,2.,1.,.7])[y];w/=w.sum()
        p=softmax(logits);g=p.copy();g[np.arange(9),y]-=1;g*=w[:,None];g0=p.copy();g0[:,0]-=1;g0*=w[:,None]
        _,grad,q=drift.transfer_loss(p,g,g0,y,labels,.7,[1.,1.5,.8,2.,1.,.7]);np.testing.assert_allclose(q.sum(1),1.,atol=1e-12)
        eps=1e-6
        for i in range(9):
            for j in range(6):
                plus=logits.copy();minus=logits.copy();plus[i,j]+=eps;minus[i,j]-=eps
                losses=[-float(w@np.log(drift.transfer(softmax(z),labels,.7)[0][np.arange(9),y])) for z in (plus,minus)]
                self.assertAlmostEqual(grad[i,j],(losses[0]-losses[1])/(2*eps),places=8)

    def test_invalid_head_rejected(self):
        for field,value in [('strength',.1),('steps',-1),('signal_scale',[0.]*112)]:
            n=copy.deepcopy(self.new);n.meta['gas_conditional_drift'][field]=value
            with self.assertRaises(ValueError):n.validate()

    def test_second_head_zero_effect_and_serialization(self):
        import gas_ethylene_drift as ethylene
        m=copy.deepcopy(self.new)
        for _ in range(8):drift.advance(m)
        before=m.predict(self.x);ethylene.initialize(m,self.x,self.y,dict(strength=.7))
        np.testing.assert_array_equal(before,m.predict(self.x));ethylene.advance(m)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'a.npz';m.save(path);n=Model.load(path)
            np.testing.assert_array_equal(n.predict(self.x),m.predict(self.x))

    def test_two_stage_weighted_gradient(self):
        rng=np.random.default_rng(91);z=rng.normal(size=(12,6))*.2;z[:6,0]+=3;z[6:,3]+=3;y=np.arange(12)%6;w=np.arange(1,7,dtype=float)[y];w/=w.sum();p=softmax(z)
        def grad(target):
            v=p.copy();v[np.arange(len(y)),target]-=1;return v*w[:,None]
        g=grad(y);g0=grad(np.zeros(12,int));g3=grad(np.full(12,3));first=np.full(12,3);second=np.full(12,1)
        _,h3,_=drift.transfer_loss(p,g3,g0,np.full(12,3),first,.7)
        _,h,q=drift.transfer_loss(p,g,g0,y,first,.7,np.arange(1,7))
        _,h,r=drift.transfer_loss(q,h,h3,y,second,.7,np.arange(1,7),3,1)
        for ix in np.ndindex(z.shape):
            plus=z.copy();minus=z.copy();plus[ix]+=1e-6;minus[ix]-=1e-6;ls=[]
            for v in (plus,minus):
                a=drift.transfer(softmax(v),first,.7)[0];b=drift.transfer(a,second,.7,3,1)[0];ls.append(-float(w@np.log(b[np.arange(12),y])))
            self.assertAlmostEqual(h[ix],(ls[0]-ls[1])/2e-6,places=8)


if __name__=='__main__':unittest.main()
