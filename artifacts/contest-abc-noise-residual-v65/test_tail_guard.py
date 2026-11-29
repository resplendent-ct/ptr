import copy,tempfile,unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np
import source_score_expert as expert
import contest_submission as app
import test_source_score_expert as fixtures
from validation_workspace import NativeB,NativeC


class TailGuardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures.ScoreExpertTests.setUpClass();cls.models=fixtures.ScoreExpertTests.models;cls.data=fixtures.ScoreExpertTests.data

    def guarded(self,key):
        model=copy.deepcopy(self.models[key])
        model.meta['source_score_expert']['tail_guard']=(dict(version=1,positive_multiplier=.65,cap_quantile=.65,cap=1286.,source_rows=7032) if key=='B' else dict(version=1,negative_multiplier=.75))
        model.validate();return model

    def test_fixed_reference_guard_reload_and_cached_validation(self):
        import json
        import stage_recovery as sr
        report=json.loads((fixtures.OUT/'sdk-score-target-v59-B-physics-development/report.json').read_text())
        m=app.backend('B').load(fixtures.ROOT/report['rounds'][-1]['checkpoint'])
        x=self.data['B']['x'][:16].copy();x[:,3]*=1.2
        state=m.meta['input_alignment'];before=m.predict(x)
        anchor=sr.reference_without_expert(m,state);reference=anchor._predict_native(x)
        original=copy.deepcopy(state['identity_model']['meta']['source_score_expert'])
        guard=dict(low=240.,high=500.,fraction=.03);state['short_reference_guard']=guard
        identity_guard=dict(low=120.,high=240.,fraction=.05);state['identity_short_reference_guard']=identity_guard
        routes=sr.route_indices(m,x)
        expected=np.where(routes==0,sr.apply_short_guard(before,reference,guard),before)
        expected=np.where(routes<0,sr.apply_short_guard(before,reference,identity_guard),expected)
        m.validate()
        snapshot=sr.remembered_alignment(m,state)
        self.assertEqual(snapshot['short_reference_guard'],guard)
        np.testing.assert_allclose(sr.entry_prediction(m,state,snapshot,x),sr.entry_prediction(m,state,state,x),rtol=1e-12,atol=1e-10)
        np.testing.assert_allclose(m.predict(x),expected,rtol=1e-12,atol=1e-10)
        from validation_workspace import NativeStore
        np.testing.assert_allclose(sr.predict(m,x,native=NativeStore({},'B').predict),expected,rtol=1e-12,atol=1e-10)
        self.assertEqual(state['identity_model']['meta']['source_score_expert'],original)
        with tempfile.TemporaryDirectory() as tmp:
            cp=Path(tmp)/'checkpoint.npz';m.save(cp);reloaded=app.backend('B').load(cp)
            np.testing.assert_allclose(reloaded.predict(x[::-1]),expected[::-1],rtol=1e-12,atol=1e-10)
            np.testing.assert_allclose(np.array([reloaded.predict(q[None])[0] for q in x]),expected,rtol=1e-12,atol=1e-10)
        state['short_reference_guard']['fraction']=.99
        with self.assertRaises(ValueError):m.validate()

    def test_old_checkpoint_keeps_original_predictions(self):
        for key,m in self.models.items():
            self.assertNotIn('tail_guard',m.meta['source_score_expert'])
            x=self.data[key]['x'];p=m.predict(x)
            with tempfile.TemporaryDirectory() as tmp:
                cp=Path(tmp)/'checkpoint.npz';m.save(cp)
                np.testing.assert_allclose(app.backend(key).load(cp).predict(x),p,rtol=1e-12,atol=1e-10)

    def test_b_positive_correction_and_active_cap(self):
        m=self.guarded('B');x=self.data['B']['x'][:4].copy();x[:,3]*=2
        p=np.array([100.,500.,1500.,2000.]);d=np.array([100.,-100.,100.,-200.])
        with patch.object(expert.trees,'predict_values',return_value=d):
            corrected=expert.prediction(m,p,expert.residual(m,x,p),1.)
        np.testing.assert_allclose(corrected,[165.,400.,1286.,1286.])

    def test_clean_query_and_zero_strength_are_unchanged(self):
        for key in 'BC':
            m=self.guarded(key);x=self.data[key]['x'];expected=self.models[key].predict(x)
            np.testing.assert_allclose(m.predict(x),expected,rtol=1e-12,atol=1e-10)
            m.meta['source_score_expert']['amount']=0.
            p=np.arange(len(x),dtype=float)*100
            np.testing.assert_array_equal(expert.combine(m,x,p),p)

    def test_c_negative_correction_only(self):
        m=self.guarded('C');x=self.data['C']['x'][:4];p=np.ones(4)*100
        with patch.object(expert,'features',return_value=(np.ones((4,74)),np.ones(4))),patch.object(expert.trees,'predict_values',return_value=np.array([-40.,40.,-20.,0.])):
            np.testing.assert_allclose(expert.prediction(m,p,expert.residual(m,x,p),1.),[70.,140.,85.,100.])

    def test_b_short_life_error_cannot_increase_at_any_strength(self):
        m=self.guarded('B');rng=np.random.default_rng(601039)
        p=rng.uniform(0,3000,10000);delta=rng.normal(0,1000,10000)
        for amount in (0.,.1,.25,.5,.75,1.):
            old=np.maximum(0,p+amount*delta);new=expert.prediction(m,p,delta,amount)
            for y in (0.,15.,30.):
                self.assertTrue(np.all(abs(new-y)<=abs(old-y)+1e-10))

    def test_reload_query_order_and_validation_cache(self):
        for key in 'BC':
            m=self.guarded(key);x=self.data[key]['x'][:16].copy();x[:,3:]*=1.1
            p=m.predict(x);workspace=(NativeB if key=='B' else NativeC)(m,x,{})
            np.testing.assert_allclose(workspace.predict(m),p,rtol=1e-12,atol=1e-10)
            with tempfile.TemporaryDirectory() as tmp:
                cp=Path(tmp)/'checkpoint.npz';m.save(cp);loaded=app.backend(key).load(cp)
                np.testing.assert_allclose(loaded.predict(x[::-1]),p[::-1],rtol=1e-12,atol=1e-10)
                np.testing.assert_allclose(np.concatenate([loaded.predict(row[None]) for row in x]),p,rtol=1e-12,atol=1e-10)

    def test_invalid_guard_configuration_rejected(self):
        for field,value in [('cap',float('nan')),('positive_multiplier',.8),('source_rows',0)]:
            m=self.guarded('B');m.meta['source_score_expert']['tail_guard'][field]=value
            with self.assertRaises(ValueError):m.validate()
        m=self.guarded('C');m.meta['source_score_expert']['tail_guard']['negative_multiplier']=.8
        with self.assertRaises(ValueError):m.validate()


if __name__=='__main__':unittest.main()
