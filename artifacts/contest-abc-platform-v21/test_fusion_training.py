import copy
import unittest
import numpy as np
from fusion_training import fused_loss,ridge_loo
from harness_c_v6.worker import source_anchor


class FusionTests(unittest.TestCase):
    def test_full_fusion_gradient(self):
        rng=np.random.default_rng(481);z=rng.normal(size=(12,6));z[:4,0]+=4;z[4:8,5]+=5
        evidence=rng.normal(size=(12,2));outputs={'shape_coef':rng.uniform(.1,1,(12,6)),'toluene_coef':rng.uniform(.2,.8,(12,1))}
        state={'gas_pair':{'pair':[0,3],'strength':.7},'gas_experts':{'shape_coef':{'strength':.4},'toluene_coef':{'strength':.6}}}
        y=np.arange(12)%6;w=np.arange(1,7)
        for strength in (0.,.6,1.):
            state['gas_experts']['toluene_coef']['strength']=strength
            _,grad,p=fused_loss(z,y,state,evidence,outputs,w)
            np.testing.assert_allclose(p.sum(1),1,atol=1e-14)
            for ix in np.ndindex(z.shape):
                plus=z.copy();minus=z.copy();plus[ix]+=1e-5;minus[ix]-=1e-5
                numeric=(fused_loss(plus,y,state,evidence,outputs,w)[0]-fused_loss(minus,y,state,evidence,outputs,w)[0])/2e-5
                self.assertAlmostEqual(numeric,grad[ix],places=7)

    def test_ridge_loo_matches_deleted_label_refit(self):
        rng=np.random.default_rng(11);phi=rng.normal(size=(11,5));target=rng.normal(size=(11,3));reg=np.eye(5)*.3
        expected=[]
        for i in range(len(phi)):
            use=np.arange(len(phi))!=i;a=phi[use];expected.append(phi[i]@np.linalg.solve(a.T@a+reg,a.T@target[use]))
        np.testing.assert_allclose(ridge_loo(phi,reg,target),expected,atol=1e-12)

    def test_no_fusion_equals_cross_entropy(self):
        rng=np.random.default_rng(10);z=rng.normal(size=(7,6));y=np.arange(7)%6
        state={'gas_pair':{'pair':[0,3],'strength':0.},'gas_experts':{}}
        loss,g,p=fused_loss(z,y,state,np.zeros((7,2)),{})
        expected=p.copy();expected[np.arange(7),y]-=1
        np.testing.assert_allclose(g,expected/7,atol=1e-14)
        self.assertAlmostEqual(loss,-np.log(p[np.arange(7),y]).mean())

    def test_c_anchor_gradient(self):
        rng=np.random.default_rng(22);params=dict(w1=rng.normal(size=(3,4)),b1=rng.normal(size=4),w2=rng.normal(size=(4,1)),b2=rng.normal(size=1))
        x=rng.normal(size=(7,3));teacher=rng.normal(size=7)
        _,grads=source_anchor(params,x,teacher,2.)
        for k,v in params.items():
            for ix in np.ndindex(v.shape):
                a=copy.deepcopy(params);b=copy.deepcopy(params);a[k][ix]+=1e-5;b[k][ix]-=1e-5
                numeric=(source_anchor(a,x,teacher,2.)[0]-source_anchor(b,x,teacher,2.)[0])/2e-5
                self.assertAlmostEqual(numeric,grads[k][ix],places=7)


if __name__=='__main__':unittest.main()
