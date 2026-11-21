import tempfile,unittest
from experiment import *
from sklearn.svm import SVC
SPEC=dict(weights=[.25,.5,.25],cutoff_factor=.8,width=0.,ramp_epochs=4)
class MarginTests(unittest.TestCase):
    def test_smo_matches_reference_solver(self):
        rng=np.random.default_rng(8);x=rng.normal(size=(60,5));y=x[:,0]+.5*x[:,1]>0;K=gas_experts.kernel(x,x,.2)
        a,b,proof=margin.solve_binary(K,y,3.);clf=SVC(C=3.,gamma=.2,class_weight='balanced',tol=1e-9).fit(x,y)
        np.testing.assert_allclose(K@a+b,clf.decision_function(x),rtol=0,atol=1e-5);self.assertLess(proof['kkt_gap'],1e-7)
    def test_mixture_gradient(self):
        rng=np.random.default_rng(81);z=rng.normal(size=(10,6));y=np.arange(10)%6;alpha=rng.uniform(0,1,10);ps={k:margin.softmax(rng.normal(size=(10,6))) for k in ['static','dynamic']};weights=[.25,.5,.25]
        def value(z):
            p=margin.softmax(z);g=p.copy();g[np.arange(10),y]-=1.;g/=10
            return margin.mixture_loss(g,p,y,alpha,ps,weights)
        _,g,_=value(z)
        for ix in np.ndindex(z.shape):
            plus=z.copy();minus=z.copy();plus[ix]+=1e-5;minus[ix]-=1e-5
            self.assertAlmostEqual((value(plus)[0]-value(minus)[0])/2e-5,g[ix],places=7)
    def test_migration_real_updates_and_resume(self):
        m=model();parent=copy.deepcopy(m);d=data('source',m);before=m.predict(d['x']);margin.initialize(m,d['x'],d['y'],SPEC)
        np.testing.assert_array_equal(before,m.predict(d['x']))
        for group in ['params','first','second']:
            for k,v in getattr(parent,group).items():np.testing.assert_array_equal(v,getattr(m,group)[k])
        expert=fusion.expert_evidence(m,d['x'],d['y']);teacher=gas_pair.softmax(m.forward(m.normalized(d['x']))[1]);support=guard.source_support(m,d['x']);m.meta['learning_rate']=2e-6
        args=dict(training_seed=42,teacher=teacher,anchor=5.,guard_support=support);snap=app.epoch_snapshot(m,parent)
        fusion.fit_epoch(m,d['x'],d['y'],expert,**args);app.require_epoch_update(m,snap)
        self.assertTrue(any(np.any(m.params[k]) for k in margin.NAMES))
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'checkpoint.npz';m.save(p);resumed=app.backend('A').load(p)
            fusion.fit_epoch(m,d['x'],d['y'],expert,**args);fusion.fit_epoch(resumed,d['x'],d['y'],expert,**args)
            self.assertEqual(m.meta,resumed.meta)
            for group in ['params','first','second']:
                for k,v in getattr(m,group).items():np.testing.assert_array_equal(v,getattr(resumed,group)[k])
            a=Path(folder)/'a.npz';b=Path(folder)/'b.npz';m.save(a);resumed.save(b);self.assertEqual(sha(a),sha(b))
        x=d['x'][:15]*np.exp(np.random.default_rng(41).normal(0,.7,(15,128)));p=m.predict(x)
        np.testing.assert_allclose(p.sum(1),1,atol=1e-14);np.testing.assert_allclose(p,np.concatenate([m.predict(v[None]) for v in x]),atol=1e-12,rtol=0)
        broken=copy.deepcopy(m);broken.meta['gas_margin_heads']['weights']=[.5,.5,.5]
        with self.assertRaises(ValueError):broken.validate()
if __name__=='__main__':unittest.main()
