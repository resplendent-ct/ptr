import copy,json,os,tempfile,unittest
from pathlib import Path
import numpy as np
import contest_submission as app
import source_score_expert as expert
from validation_workspace import NativeB,NativeC

ROOT=Path(os.environ.get('PTR_WORKSPACE',Path(__file__).resolve().parents[2]))
OUT=ROOT/'output/score_target_v59_20261128'


class ScoreExpertTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models={};cls.data={}
        for key,tag in [('B','B-physics-development'),('C','C-development')]:
            report=json.loads((OUT/f'sdk-score-target-v59-{tag}/report.json').read_text())
            checkpoint=ROOT/report['rounds'][1]['checkpoint']
            model=app.backend(key).load(checkpoint);cls.models[key]=model
            pack='cpu-b-rul-20261110-v1' if key=='B' else 'cpu-c-guide-20261110-v1'
            rows=[json.loads(l) for l in (ROOT/pack/'public/validation.jsonl').read_text().splitlines()]
            cls.data[key]=app.rows_data(rows[::max(1,len(rows)//256)],model)

    def test_original_reference_and_zero_introduction(self):
        model=app.backend('B').load(ROOT/'cpu-b-rul-20261110-v1/checkpoint.npz')
        x=self.data['B']['x'];before=model.predict(x);first=copy.deepcopy(model.first)
        expert.initialize_reference(model)
        np.testing.assert_array_equal(model.predict(x),before)
        np.testing.assert_allclose(expert.reference('B',model,x),before,rtol=1e-14)
        for name,value in first.items():np.testing.assert_array_equal(model.first[name],value)

    def test_physical_gate_clean_and_corrupted_queries(self):
        m=self.models['B'];x=self.data['B']['x'];g=m.meta['source_score_expert']['geometry']
        _,clean=expert.features('B',m,x,m.predict(x),g)
        np.testing.assert_array_equal(clean,np.zeros(len(x)))
        q=x.copy();q[:,3]*=2
        _,active=expert.features('B',m,q,m.predict(q),g)
        self.assertTrue(np.all(active==1))

    def test_reload_and_single_query_order_invariance(self):
        for key,m in self.models.items():
            x=self.data[key]['x'][:12].copy();x[:,3:]*=1.13
            expected=m.predict(x)
            with tempfile.TemporaryDirectory() as tmp:
                cp=Path(tmp)/'checkpoint.npz';m.save(cp);loaded=app.backend(key).load(cp)
                np.testing.assert_allclose(loaded.predict(x),expected,rtol=1e-12,atol=1e-10)
                np.testing.assert_allclose(loaded.predict(x[::-1]),expected[::-1],rtol=1e-12,atol=1e-10)
                np.testing.assert_allclose(np.concatenate([loaded.predict(row[None,:]) for row in x]),expected,rtol=1e-12,atol=1e-10)

    def test_live_validation_workspace_matches_prediction(self):
        for key,m in self.models.items():
            x=self.data[key]['x'].copy();x[:,3:]*=1.07
            workspace=(NativeB if key=='B' else NativeC)(m,x,{})
            np.testing.assert_allclose(workspace.predict(m),m.predict(x),rtol=1e-12,atol=1e-10)

    def test_noop_strength_and_invalid_state(self):
        for key,original in self.models.items():
            m=copy.deepcopy(original);x=self.data[key]['x'];p=np.arange(len(x),dtype=float)
            m.meta['source_score_expert']['amount']=0
            np.testing.assert_array_equal(expert.combine(m,x,p),p)
            m.meta['source_score_expert']['amount']=1.01
            with self.assertRaises(ValueError):m.validate()
        m=copy.deepcopy(self.models['B']);m.meta['source_score_expert']['geometry']['physics_threshold'][0]=-1
        with self.assertRaises(ValueError):m.validate()

    def test_score_clips_aggregates_and_preserves_negative_worst(self):
        result=expert.gain_score([-1.,.8,1.4])
        self.assertAlmostEqual(result['score'],2.)
        self.assertEqual(result['worst_gain'],-1.)
        self.assertAlmostEqual(expert.gain_score([.4,.7,1.])['score'],3.5+2/3)

    def test_candidate_includes_portable_expert(self):
        for key,m in self.models.items():
            with tempfile.TemporaryDirectory() as tmp:
                cp=Path(tmp)/'checkpoint.npz';m.save(cp)
                destination=Path(tmp)/'candidate';app.package_candidate(key,cp,destination)
                self.assertTrue((destination/'source_score_expert.py').is_file())

    def test_extra_stage_memories_respect_total_geometry_budget(self):
        import stage_recovery as sr
        for key,tag in [('B','B-physics-development'),('C','C-development')]:
            report=json.loads((OUT/f'sdk-score-target-v59-{tag}/report.json').read_text())
            model=app.backend(key).load(ROOT/report['rounds'][-1]['checkpoint'])
            state=copy.deepcopy(model.meta['input_alignment'])
            original=copy.deepcopy(state)
            expert.bound_memories(model,state)
            self.assertEqual(state,original)
            base=copy.deepcopy(state['memories'][0]);base.pop('risk_anchor',None)
            state.pop('risk_anchor',None)
            state['memories']=[]
            for i in range(3):
                entry=copy.deepcopy(base);entry['offset'][0]+=i+1
                state['memories'].append(entry)
            self.assertGreater(expert.parameter_footprint(model,state),100000)
            expert.bound_memories(model,state)
            self.assertLessEqual(expert.parameter_footprint(model,state),99936)
            sr.validate_anchors(state)


if __name__=='__main__':unittest.main()
