import copy,tempfile,unittest,json
from pathlib import Path
import numpy as np
from harness_c_v6.model import Model
import source_support_guard as guard

class SourceSupportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng=np.random.default_rng(377)
        labels=np.repeat(np.arange(6),200)
        setting=np.c_[labels*10.,labels*.12,labels*15.]+rng.normal(0,.001,(1200,3))
        # Strongly correlated sensors expose off-manifold small perturbations.
        health=rng.normal(size=(1200,1));sensors=100+labels[:,None]*30+health@np.linspace(1,2,21)[None,:]+rng.normal(0,.02,(1200,21))
        cls.x=np.c_[sensors,setting];cls.y=np.maximum(0.,100-health[:,0]*20)
        paths=[json.dumps([['key','sensors'],['index',i]]) for i in range(21)]+[json.dumps([['key','settings'],['index',i]]) for i in range(3)]
        cls.base=Model('regression',paths,[],cls.x,cls.y,hidden=8)
        cls.model=copy.deepcopy(cls.base);guard.initialize(cls.model,cls.x,cls.y)

    def test_zero_effect_and_inherited_states(self):
        np.testing.assert_allclose(self.model.predict(self.x),self.base.predict(self.x),rtol=1e-12,atol=1e-10)
        for group in ('params','first','second'):
            for k,v in getattr(self.base,group).items():np.testing.assert_array_equal(v,getattr(self.model,group)[k])

    def test_off_support_reference_and_independent_queries(self):
        m=copy.deepcopy(self.model);m.params['b2']+=4.
        q=self.x[:18].copy();q[1::2,4]+=3.
        use=guard.outside(m,q);self.assertTrue(use[1::2].all())
        out=m.predict(q);np.testing.assert_allclose(out[use],self.base.predict(q[use]),rtol=1e-12,atol=1e-10)
        self.assertTrue(np.any(~use));self.assertTrue(np.any(abs(out[~use]-self.base.predict(q[~use]))>1.))
        ids=[3,0,3,11,8,1];np.testing.assert_allclose(m.predict(q[ids]),out[ids],rtol=1e-12,atol=1e-10)
        np.testing.assert_allclose(np.array([m.predict(row[None,:])[0] for row in q]),out,rtol=1e-12,atol=1e-10)

    def test_portable_reload_and_invalid_geometry(self):
        m=copy.deepcopy(self.model)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'m.npz';m.save(p);loaded=Model.load(p)
            np.testing.assert_array_equal(m.predict(self.x),loaded.predict(self.x))
        m.meta['source_support_guard']['precision'][0][0][0]=-1.
        with self.assertRaises(ValueError):m.validate()

    def test_reference_is_frozen_during_real_training(self):
        import contest_submission as app
        from harness_c_v6 import worker
        m=copy.deepcopy(self.model);d=dict(x=self.x,y=self.y,groups=None,group_membership_known=False)
        plan=app.plans_for('C',m,d)['condition_capacity'];worker.migrate(m,self.x,plan)
        before={k:m.params[k].copy() for k in guard.NAMES};backbone=m.params['w1'].copy()
        worker.fit_epoch(m,d,plan)
        self.assertFalse(np.array_equal(backbone,m.params['w1']))
        for k,v in before.items():np.testing.assert_array_equal(v,m.params[k])

    def test_compensation_reference_uses_unguarded_backbone(self):
        import contest_submission as app
        import source_compensation as comp
        from harness_c_v6 import worker
        m=copy.deepcopy(self.model)
        worker.migrate(m,self.x,app.plans_for('C',m)['condition_capacity'])
        m.params['b2']+=2.
        before=m.predict(self.x)
        self.assertTrue(guard.outside(m,self.x).any())
        comp.initialize(m,self.x,self.y,dict(leaves=7,strength=.1))
        np.testing.assert_array_equal(m.predict(self.x),before)
        np.testing.assert_allclose(comp.reference(m,m.normalized(self.x)),m._predict_unguarded(self.x),atol=1e-10)
        comp.advance(m)
        q=self.x[:12].copy();q[:,4]+=3.
        np.testing.assert_allclose(m.predict(q),self.base.predict(q),atol=1e-10)

    def test_prepared_training_matches_uncached_on_new_projection(self):
        import contest_submission as app
        from harness_c_v6 import worker
        a=copy.deepcopy(self.model);plan=app.plans_for('C',a)['condition_capacity']
        worker.migrate(a,self.x,plan);b=copy.deepcopy(a)
        for raw in (self.x,self.x+.01):
            data=dict(x=raw,y=self.y,groups=None,group_membership_known=False)
            ready=worker.prepare_training(b,data,plan)
            for _ in range(2):
                worker.fit_epoch(a,data,plan);worker.fit_epoch(b,data,plan,prepared=ready)
            for group in ('params','first','second'):
                for name,v in getattr(a,group).items():np.testing.assert_array_equal(v,getattr(b,group)[name])
            self.assertEqual(a.meta,b.meta)

    def test_fallback_bound_is_source_fitted_and_ramped(self):
        m=copy.deepcopy(self.model);s=m.meta['source_support_guard']
        self.assertEqual(s['cap'],np.quantile(self.y,.95))
        value=np.array([s['cap']-2,s['cap']+100])
        np.testing.assert_array_equal(guard.bound_reference(m,value),value)
        s['steps']=4;self.assertEqual(guard.bound_reference(m,value)[1],s['cap']+50)
        s['steps']=8;np.testing.assert_array_equal(guard.bound_reference(m,value),np.minimum(value,s['cap']))

if __name__=='__main__':unittest.main()
