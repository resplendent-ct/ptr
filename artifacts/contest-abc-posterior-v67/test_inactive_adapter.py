import copy,json,tempfile,unittest
from pathlib import Path
import numpy as np
import contest_submission as app
import inactive_adapter as adapter
import source_score_expert as expert
import stage_recovery as sr

ROOT=Path(__file__).resolve().parents[2]
class InactiveAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model=app.backend('C').load(ROOT/'output/reference_floor_v61_20261129/adapter-direct-C/checkpoint.npz')
        folder=ROOT/'output/tail_guard_v60_20261128/sdk-tail-guard-v60-C-linux-release'
        cls.data={s:app.rows_data([json.loads(l) for l in (folder/s/'validation.jsonl').read_text().splitlines()][::100],cls.model) for s in ('clean','noise')}
    def test_reload_single_order_and_readonly_state(self):
        m=self.model;x=self.data['noise']['x'][:24];meta=json.dumps(m.meta,sort_keys=True);p=m.predict(x)
        np.testing.assert_allclose(np.array([m.predict(q[None])[0] for q in x]),p,rtol=1e-12,atol=1e-9)
        np.testing.assert_array_equal(m.predict(x[::-1]),p[::-1]);self.assertEqual(meta,json.dumps(m.meta,sort_keys=True))
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'checkpoint.npz';m.save(path);n=app.backend('C').load(path);np.testing.assert_array_equal(n.predict(x),p)
    def test_clean_gate_zero_and_noop_strength(self):
        m=copy.deepcopy(self.model);x=self.data['clean']['x'];state=adapter.state_of(m);_,gate=adapter.inputs_and_gate(m,x,state);self.assertFalse(np.any(gate & (sr.route_indices(m,x)<0)));p=m.predict(x);state['amount']=0.;np.testing.assert_array_equal(m.predict(x),p)
        x=self.data['noise']['x'];p=m.predict(x);state.pop('amount');state['amount']=0.;np.testing.assert_array_equal(adapter.combine(m,x,p),p)
    def test_validation_cache_and_portable_source(self):
        from validation_workspace import NativeStore
        m=self.model;x=self.data['noise']['x'];np.testing.assert_allclose(sr.predict(m,x,native=NativeStore({},'C').predict),m.predict(x),rtol=1e-12,atol=1e-9)
        with tempfile.TemporaryDirectory() as d:
            cp=Path(d)/'checkpoint.npz';m.save(cp);folder=Path(d)/'candidate';app.package_candidate('C',cp,folder);self.assertTrue((folder/'inactive_adapter.py').exists())
    def test_invalid_density_rejected(self):
        m=copy.deepcopy(self.model);adapter.state_of(m)['variance'][0][0]=0
        with self.assertRaises(ValueError):m.validate()
    def test_untried_adapter_precedes_ordinary_frozen_training(self):
        import continuation_policy as policy
        plans={'clean_polish':dict(max_epochs=8), 'inactive_source_adapter':dict(max_epochs=96)}
        result=policy.assessment('C','parent',{'train_rows':1000,'validation_rows':1000},plans,[],600)
        self.assertEqual(result['eligible_routes'][0],'inactive_source_adapter')
    def test_b_reference_floor_preserves_any_shortlife_target(self):
        from types import SimpleNamespace
        rng=np.random.default_rng(610901);p=rng.uniform(0,4000,10000);delta=rng.normal(0,2000,len(p));m=SimpleNamespace(meta={'source_score_expert':{'dataset':'B','tail_guard':dict(version=2,positive_multiplier=.65,cap=1286.,reference_floor=True,down_multiplier=1.1)}})
        for amount in (0.,.25,.5,.75,1.):
            q=expert.prediction(m,p,delta,amount)
            for y in (0.,15.,30.):self.assertTrue(np.all(abs(q-y)<=abs(p-y)+1e-10))
            np.testing.assert_array_equal(q[p<=30],p[p<=30])
if __name__=='__main__':unittest.main()
