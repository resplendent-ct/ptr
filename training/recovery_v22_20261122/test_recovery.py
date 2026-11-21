import tempfile, unittest
from common import *
from selection_rules import asymmetric_huber, nasa_score, short_life_preserved
import residual_branch as residual


class RecoveryTests(unittest.TestCase):
    def test_bounded_residual_gradient(self):
        state={'output_cap_normalized':.2}
        z=np.array([[-100.],[-.3],[0.],[.1],[100.]])
        out,grad=residual.output_and_derivative(z,state)
        numeric=(residual.output_and_derivative(z+1e-6,state)[0]-residual.output_and_derivative(z-1e-6,state)[0])/2e-6
        np.testing.assert_allclose(grad,numeric,atol=1e-9)
        self.assertLessEqual(float(np.max(abs(out))),.2)

    def test_asymmetric_loss_gradient(self):
        e=np.array([-10.,-.4,.2,12.]);w=np.array([1.,2.,1.,.5])
        loss,g=asymmetric_huber(e,w,.8,2.)
        for i in range(len(e)):
            shift=np.zeros_like(e);shift[i]=1e-6
            numeric=(asymmetric_huber(e+shift,w,.8,2.)[0]-asymmetric_huber(e-shift,w,.8,2.)[0])/2e-6
            self.assertAlmostEqual(g[i],numeric,places=7)
        self.assertTrue(np.isfinite(loss))
        self.assertAlmostEqual(nasa_score(np.array([10.,0.]),np.array([0.,13.])),2*np.expm1(1.))

    def test_selection_guards(self):
        self.assertTrue(app.improves('A',{'accuracy':.91,'macro_f1':.8},{'accuracy':.90,'macro_f1':.8}))
        self.assertFalse(app.improves('A',{'accuracy':.91,'macro_f1':.79},{'accuracy':.90,'macro_f1':.8}))
        self.assertFalse(app.improves('C',{'rmse':8,'mae':5,'nasa_score':101},{'rmse':9,'mae':6,'nasa_score':100}))
        base=[dict(lower=0,upper=30,samples=10,rmse=100.)]
        self.assertTrue(short_life_preserved([dict(base[0],rmse=103.)],base))
        self.assertFalse(short_life_preserved([dict(base[0],rmse=103.001)],base))
        self.assertTrue(app.improves('A',{'accuracy':.9,'macro_f1':.81},{'accuracy':.9,'macro_f1':.8}))
        self.assertTrue(app.improves('C',{'rmse':8,'mae':5,'nasa_score':101},{'rmse':9,'mae':6,'nasa_score':100},{'reference_reproduction':True}))

    def test_b_control_sequence_cannot_be_skipped(self):
        plans={k:{'route':k} for k in ['log_physics','clean_polish','physical_residual','late_penalty']}
        data={'train_rows':8,'validation_rows':8}
        for count,expected in enumerate(['log_physics','clean_polish','physical_residual','log_physics']):
            state=app.policy.assessment('B','parent',data,plans,[{'training':None}]*count,600)
            self.assertEqual(state['eligible_routes'],[expected])
            self.assertEqual(app.policy.choose('late_penalty',state,600)[0],expected)

    def test_current_source_dictionary_extension_preserves_predictions(self):
        import gas_margin_heads as margin
        cp=ROOT/'output/platform_margin_v21_20261121/replay/A/round-3/candidate/checkpoint.npz'
        m=app.backend('A').load(cp);d,_,_=dataset('A','train',m)
        self.assertTrue(all(v['added']==0 for v in margin.extend_source_dictionary(m,d['x']).values()))
        probe=d['x'][:20]*1.05;before=m.predict(probe);old=copy.deepcopy(m.params)
        evidence=margin.extend_source_dictionary(m,probe,max_new=8)
        self.assertTrue(any(v['added'] for v in evidence.values()))
        np.testing.assert_allclose(m.predict(probe),before,rtol=0,atol=1e-14)
        for name in ['margin_static_coef','margin_dynamic_coef']:
            np.testing.assert_array_equal(m.params[name][:len(old[name])],old[name])

    def test_residual_migration_and_resume(self):
        parent=app.backend('B').load(ROOT/'cpu-b-rul-20261110-v1/checkpoint.npz')
        d,_,_=dataset('B','train',parent)
        d=dict(d,x=d['x'][:128],y=d['y'][:128],groups=d['groups'][:128])
        m=copy.deepcopy(parent);before=m.predict(d['x'])
        residual.initialize(m,d['x'],d['y'],dict(kind='life_physical',count=10,learning_rate=.003,output_cap_minutes=120.))
        np.testing.assert_array_equal(m.predict(d['x']),before)
        import importlib
        worker=importlib.import_module(app.PACKAGES['B']+'.worker')
        p=app.plans_for('B',m,d)['log_physics']
        worker.migrate(m,d['x'],p);worker.fit_epoch(m,d,p)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'checkpoint.npz';m.save(path);loaded=app.backend('B').load(path)
            worker.fit_epoch(m,d,p);worker.fit_epoch(loaded,d,p)
            for k in m.params:np.testing.assert_array_equal(m.params[k],loaded.params[k])
            np.testing.assert_array_equal(m.predict(d['x']),loaded.predict(d['x']))

if __name__=='__main__':unittest.main()
