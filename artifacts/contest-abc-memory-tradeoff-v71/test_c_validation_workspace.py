import copy,unittest
import numpy as np
import contest_submission as app
import stage_recovery
from validation_workspace import NativeC,NativeStore


class CValidationWorkspaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from test_source_support_guard import SourceSupportTests
        from harness_c_v6 import worker
        import source_compensation as compensation
        SourceSupportTests.setUpClass();cls.x=SourceSupportTests.x;cls.y=SourceSupportTests.y
        cls.model=copy.deepcopy(SourceSupportTests.model)
        worker.migrate(cls.model,cls.x,app.plans_for('C',cls.model)['condition_capacity'])
        compensation.initialize(cls.model,cls.x,cls.y,dict(leaves=7,strength=.1))

    def test_live_backbone_compensation_and_fallback_ramps_match_native(self):
        from harness_c_v6 import worker
        model=copy.deepcopy(self.model);plan=app.plans_for('C',model)['clean_polish']
        d=dict(x=self.x,y=self.y,groups=None,group_membership_known=False)
        for delta in [0.,3.]:
            q=self.x[::4].copy();q[:,4]+=delta;workspace=NativeC(model,q,plan)
            for _ in range(2):
                worker.fit_epoch(model,d,plan)
                np.testing.assert_array_equal(workspace.predict(model),model.predict(q))

    def test_calibrated_current_memory_and_reference_match_native(self):
        from test_stage_memory import CalibrationMemoryTests
        from harness_c_v6.model import Model
        model=CalibrationMemoryTests().model(Model);store=NativeStore({},'C')
        q=np.array([[0.]*34,[10.]*34,[-10.]*34,[10.]*34])
        for _ in range(2):
            np.testing.assert_array_equal(stage_recovery.predict(model,q,native=store.predict),model.predict(q))
            model.params['b2']+=3.


if __name__=='__main__':unittest.main()
