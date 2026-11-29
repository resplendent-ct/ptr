import copy,json,tempfile,unittest
from pathlib import Path
import numpy as np
import contest_submission as app
import stage_recovery
from validation_workspace import NativeB,NativeStore


class ValidationWorkspaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from test_source_risk_envelope import SourceEnvelopeTests
        SourceEnvelopeTests.setUpClass()
        cls.model=SourceEnvelopeTests.model;cls.x=SourceEnvelopeTests.x;cls.y=SourceEnvelopeTests.y

    def test_live_epochs_refinement_and_new_projection_match_native(self):
        from harness_b_router_v17 import worker
        for refine in (False,True):
            model=copy.deepcopy(self.model);plan=app.plans_for('B',model)['clean_polish']
            plan.update(source_risk_envelope={'enabled':True},risk_kernel_refinement={'damping':.1} if refine else None)
            for raw in (self.x,self.x*1.03):
                validation=raw[::3];workspace=NativeB(model,validation,plan)
                data=dict(x=raw,y=self.y,groups=None,group_membership_known=False)
                for _ in range(2):
                    worker.fit_epoch(model,data,plan)
                    np.testing.assert_array_equal(workspace.predict(model),model.predict(validation))

    def test_calibration_store_preserves_references_and_current_updates(self):
        from test_stage_memory import CalibrationMemoryTests
        model=CalibrationMemoryTests().model();store=NativeStore({})
        x=np.array([[0.]*34,[10.]*34,[-10.]*34,[10.]*34])
        for _ in range(3):
            np.testing.assert_array_equal(stage_recovery.predict(model,x,native=store.predict),model.predict(x))
            model.params['b2']+=2.
        np.testing.assert_array_equal(stage_recovery.predict(model,x[::-1],native=store.predict),model.predict(x[::-1]))

    def test_store_is_bounded_and_not_persisted(self):
        model=copy.deepcopy(self.model);store=NativeStore({});store.limit=200000
        for i in range(20):store.predict(model,self.x[:24]*(1+i*.01))
        self.assertLessEqual(store.bytes,store.limit);self.assertLessEqual(len(store.cache),16)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'checkpoint.npz';model.save(path);loaded=type(model).load(path)
            np.testing.assert_array_equal(loaded.predict(self.x[:24]),model.predict(self.x[:24]))
            self.assertNotIn('validation_store',loaded.__dict__)

    def test_compact_state_preserves_complete_values(self):
        value={'history':[{'steps':12,'weights':[1.23456789012345,-0.,3.],'label':'工况'}]*20}
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'history.json';app.write_json(path,value)
            self.assertEqual(json.loads(path.read_text()),value)
            self.assertLess(path.stat().st_size,len(json.dumps(value,ensure_ascii=False,indent=2).encode()))


if __name__=='__main__':unittest.main()
