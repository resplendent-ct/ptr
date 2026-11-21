import tempfile,unittest
from experiment import *

SPEC=dict(cutoff_factor=.8,width=.05,shape_strength=.2,odds_weight=4.,evidence_cap=math.log(3.),ramp_epochs=4)
class GuardTests(unittest.TestCase):
    def test_guarded_mixture_gradient(self):
        rng=np.random.default_rng(914);logits=rng.normal(size=(12,6));logits[:4,0]+=4;logits[4:8,5]+=3
        y=np.arange(12)%6;evidence=rng.normal(size=(12,2));outputs={'shape_coef':rng.uniform(.1,1,(12,6)),'toluene_coef':rng.uniform(.05,.9,(12,1))}
        cfg=dict(SPEC,source_prior=.166,source_reference=.95,strength=1.)
        state={'gas_pair':{'pair':[0,3],'strength':.7},'gas_experts':{'shape_coef':{'strength':.4},'toluene_coef':{'strength':1.}},'gas_support_guard':cfg}
        support=np.array([.6,.72,.745,.9]*3);weights=np.arange(1,7)
        for strength in [0.,.5,1.]:
            cfg['strength']=strength
            _,g,p=fusion.guarded_loss(logits,y,state,evidence,outputs,support,weights)
            np.testing.assert_allclose(p.sum(1),1,atol=1e-14)
            for ix in np.ndindex(logits.shape):
                plus=logits.copy();minus=logits.copy();plus[ix]+=1e-5;minus[ix]-=1e-5
                numeric=(fusion.guarded_loss(plus,y,state,evidence,outputs,support,weights)[0]-fusion.guarded_loss(minus,y,state,evidence,outputs,support,weights)[0])/2e-5
                self.assertAlmostEqual(numeric,g[ix],places=7)

    def test_migration_inference_and_invalid_metadata(self):
        m=model();source=data('source',m);x=source['x'][:20]*np.exp(np.random.default_rng(2).normal(0,1,(20,128)));before=m.predict(x)
        guard.initialize(m,source['x'],source['y'],SPEC);np.testing.assert_array_equal(before,m.predict(x))
        for _ in range(4):guard.advance(m)
        m.validate();p=m.predict(x);self.assertGreater(np.max(abs(p-before)),1e-4)
        np.testing.assert_allclose(p.sum(1),1,atol=1e-14);self.assertTrue(np.isfinite(p).all());self.assertTrue((p>=0).all())
        np.testing.assert_allclose(p,np.concatenate([m.predict(v[None]) for v in x]),rtol=0,atol=1e-12)
        order=np.random.default_rng(1).permutation(len(x));np.testing.assert_allclose(p[order],m.predict(x[order]),rtol=0,atol=1e-12)
        for key,value in [('source_prior',float('nan')),('source_prior',1.),('width',-.1),('steps',-1),('strength',.3)]:
            broken=copy.deepcopy(m);broken.meta['gas_support_guard'][key]=value
            with self.assertRaises(ValueError):broken.validate()
        wrong=model()
        with self.assertRaises(ValueError):guard.initialize(wrong,source['x'][::-1],source['y'][::-1],SPEC)

    def test_real_updates_and_exact_resume(self):
        m=model();parent=copy.deepcopy(m);d=data('source',m);guard.initialize(m,d['x'],d['y'],SPEC);m.meta['learning_rate']=2e-6
        expert=fusion.expert_evidence(m,d['x'],d['y']);teacher=gas_pair.softmax(m.forward(m.normalized(d['x']))[1]);support=guard.source_support(m,d['x'])
        kwargs=dict(training_seed=42,teacher=teacher,anchor=5.,guard_support=support)
        snap=app.epoch_snapshot(m,parent);fusion.fit_epoch(m,d['x'],d['y'],expert,**kwargs);u=app.require_epoch_update(m,snap);self.assertEqual(u['steps_after']-u['steps_before'],4)
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'checkpoint.npz';m.save(p);resumed=app.backend('A').load(p)
            fusion.fit_epoch(m,d['x'],d['y'],expert,**kwargs);fusion.fit_epoch(resumed,d['x'],d['y'],expert,**kwargs)
            self.assertEqual(m.meta,resumed.meta)
            for group in ['params','first','second']:
                for k,v in getattr(m,group).items():np.testing.assert_array_equal(v,getattr(resumed,group)[k])
            np.testing.assert_array_equal(m.mean,parent.mean);np.testing.assert_array_equal(m.scale,parent.scale)
            for name,state in parent.meta['gas_experts'].items():
                for k in ['mean','scale','centers','gamma']:self.assertEqual(state[k],m.meta['gas_experts'][name][k])
            a=Path(folder)/'a.npz';b=Path(folder)/'b.npz';m.save(a);resumed.save(b);self.assertEqual(sha(a),sha(b))

if __name__=='__main__':unittest.main()
