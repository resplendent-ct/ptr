import unittest
from types import SimpleNamespace
import continuation_policy as base
import adaptive_policy as adaptive


class EnvelopeExplorationTests(unittest.TestCase):
    def assess(self, history, calibration=False):
        plans={'risk_kernel_refine':{},'source_risk_envelope':{},'risk_continue':{}}
        if calibration:plans['sensor_recalibration']={}
        assessment=base.assessment('B','current',{},plans,history,60.)
        return adaptive.enrich('B',assessment,history,{},SimpleNamespace(meta={}))

    def record(self,family,gain=0.,complete=False,parent='old',epochs=8):
        return dict(family=family,round=1,parent_sha256=parent,projection={},
                    plan_sha256=base.plan_digest({}),training=dict(epochs=epochs,
                    search_complete=complete,parent={'rmse':100.},selected={'rmse':100.-gain},
                    seconds=2.,best_epoch=int(gain>0)))

    def test_new_envelope_precedes_known_success_but_not_calibration(self):
        history=[self.record('risk_kernel_refine',gain=1.)]
        self.assertEqual(self.assess(history)['eligible_routes'][0],'source_risk_envelope')
        self.assertEqual(self.assess(history,True)['eligible_routes'][0],'sensor_recalibration')

    def test_measured_envelope_reverts_to_utility_ranking(self):
        history=[self.record('risk_kernel_refine',gain=1.),self.record('source_risk_envelope')]
        self.assertEqual(self.assess(history)['eligible_routes'][0],'risk_kernel_refine')

    def test_completed_failed_probe_is_not_reopened(self):
        history=[self.record('source_risk_envelope',complete=True,parent='current')]
        self.assertNotIn('source_risk_envelope',self.assess(history)['eligible_routes'])


if __name__=='__main__':unittest.main()
