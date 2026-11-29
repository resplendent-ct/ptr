import copy,tempfile,unittest
from pathlib import Path
import numpy as np
import source_life_risk as risk
import source_risk_envelope as envelope
from harness_b_router_v17.model import Model


class SourceEnvelopeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng=np.random.default_rng(198)
        cls.x=np.exp(rng.normal(size=(800,34)))
        cls.y=np.maximum(0.,1000+900*np.log(cls.x[:,0])+50*rng.normal(size=800))
        cls.base=Model('regression',[str(i) for i in range(34)],[],cls.x,cls.y,hidden=8)
        cls.base.fit(cls.x,cls.y,1)
        risk.initialize(cls.base,cls.x,cls.y,dict(seed=42))
        cls.base.meta['source_life_risk']['steps']=8
        cls.model=copy.deepcopy(cls.base)
        envelope.initialize(cls.model,cls.x,cls.y,dict(seed=42))

    def test_introduction_preserves_all_parent_weights_and_adam(self):
        np.testing.assert_array_equal(self.base.predict(self.x),self.model.predict(self.x))
        for group in ('params','first','second'):
            for k,v in getattr(self.base,group).items():
                np.testing.assert_array_equal(v,getattr(self.model,group)[k])

    def test_saved_portable_gate_matches_batches_reorder_and_repeats(self):
        model=copy.deepcopy(self.model)
        for _ in range(6):envelope.advance(model)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'envelope.npz';model.save(p);loaded=Model.load(p)
            a=model.predict(self.x[:20]);np.testing.assert_array_equal(a,loaded.predict(self.x[:20]))
            ix=[8,2,2,1,18,0]
            np.testing.assert_allclose(loaded.predict(self.x[ix]),a[ix],atol=1e-10,rtol=1e-10)
            np.testing.assert_allclose([loaded.predict(self.x[i:i+1])[0] for i in range(20)],a,atol=1e-10,rtol=1e-10)

    def test_derivative_and_monotone_bounded_correction(self):
        s=dict(self.model.meta['source_risk_envelope'],steps=6)
        base=np.array([0.,50.,s['target']+20,700.,1200.]);prob=np.array([1.,.96,.97,.99,1.])
        out,d=envelope.mixture(base,prob,s);self.assertTrue(np.all(out<=base))
        self.assertEqual(out[1],base[1]);self.assertTrue(np.all(d>=0))
        eps=1e-4
        numeric=(envelope.mixture(base[1:]+eps,prob[1:],s)[0]-envelope.mixture(base[1:]-eps,prob[1:],s)[0])/(2*eps)
        np.testing.assert_allclose(d[1:],numeric,atol=1e-8,rtol=1e-8)

    def test_malformed_forest_or_bounds_rejected(self):
        m=copy.deepcopy(self.model);m.meta['source_risk_envelope']['maximum']=1.
        with self.assertRaises(ValueError):m.validate()
        m=copy.deepcopy(self.model);m.meta['source_risk_envelope']['geometry']['nodes'][0][1]=0
        with self.assertRaises(ValueError):m.validate()
        m=copy.deepcopy(self.base)
        with self.assertRaises(ValueError):envelope.initialize(m,self.x,np.zeros(len(self.x)),{})

    def test_prepared_training_preserves_updates_and_new_projection(self):
        import contest_submission as app
        from harness_b_router_v17 import worker
        for refine in (False,True):
            a=copy.deepcopy(self.model);b=copy.deepcopy(self.model)
            plan=app.plans_for('B',a)['clean_polish']
            plan.update(source_risk_envelope={},risk_kernel_refinement=dict(damping=.1) if refine else None)
            for raw in (self.x,self.x*1.03):
                data=dict(x=raw,y=self.y,groups=None,group_membership_known=False)
                ready=worker.prepare_training(b,data,plan)
                self.assertEqual('risk_heads' in ready,not refine)
                for _ in range(2):
                    worker.fit_epoch(a,data,plan);worker.fit_epoch(b,data,plan,prepared=ready)
                for group in ('params','first','second'):
                    for name,v in getattr(a,group).items():np.testing.assert_array_equal(v,getattr(b,group)[name])
                self.assertEqual(a.meta,b.meta)

    def test_source_route_precedes_exhausted_refit_and_keeps_sensor_priority(self):
        import continuation_policy as cp
        plans={k:{} for k in ('risk_kernel_refine','risk_continue','source_risk_envelope')}
        policy=cp.assessment('B','p',{},plans,[],60.)
        self.assertEqual(policy['eligible_routes'][0],'source_risk_envelope')
        policy=cp.assessment('B','p',{},dict(plans,sensor_recalibration={}),[],60.)
        self.assertIn('sensor_recalibration',policy['eligible_routes'])


if __name__=='__main__':unittest.main()
