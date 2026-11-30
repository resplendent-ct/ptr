import unittest
import numpy as np
from recovery_grid import choose
from stage_recovery import risk_configurations
from continuation_policy import regression_ranges
from selection_rules import short_life_preserved


def reference(calibrated,anchors,mask,target,configurations,before,ranges):
    best=None;chosen=None;chosen_anchor=None;prediction=None;feasible=0
    for name,anchor in anchors:
        for cfg in configurations:
            if cfg is None and name is not None:continue
            q=calibrated if cfg is None else np.where(mask&(anchor<=cfg['low'])&(calibrated<=cfg['high']),anchor+cfg['fraction']*(calibrated-anchor),calibrated)
            error=q-target;score=dict(rmse=float(np.sqrt(np.mean(error**2))),mae=float(np.mean(abs(error))))
            allowed=score['rmse']<before['rmse']-.001
            if allowed:
                feasible+=1
                if best is None or score['rmse']<best['rmse']:best=score;chosen=cfg;chosen_anchor=name;prediction=q.copy()
    return best,chosen,chosen_anchor,prediction,feasible


class RecoveryGridTests(unittest.TestCase):
    def compare(self,y,base,anchor,mask):
        candidates=risk_configurations();before=dict(mae=float(np.mean(abs(anchor-y))),rmse=float(np.sqrt(np.mean((anchor-y)**2))))
        args=(base,[(None,anchor),('previous',anchor*.97)],mask,y,candidates,before,regression_ranges(anchor,y))
        expected=reference(*args);actual=choose(*args)
        self.assertEqual(expected[:3],actual[:3]);self.assertEqual(expected[4],actual[4])
        if expected[3] is None:self.assertIsNone(actual[3])
        else:np.testing.assert_array_equal(expected[3],actual[3])

    def test_full_grid_preserves_scores_ties_and_feasible_count(self):
        rng=np.random.default_rng(123)
        for n in [1,37,1679]:
            y=rng.uniform(0,500,n);base=np.maximum(0,y+rng.normal(0,70,n));anchor=np.maximum(0,y+rng.normal(0,150,n))
            self.compare(y,base,anchor,rng.random(n)>.2)

    def test_overall_rmse_can_accept_short_and_mae_tradeoff(self):
        y=np.array([0.,100.,100.,100.]);anchor=y+np.array([0.,0.,0.,10.])
        proposed=y+np.array([4.,4.,4.,4.])
        before=dict(rmse=5.,mae=2.5)
        result=choose(proposed,[(None,anchor)],np.ones(4,dtype=bool),y,[None],before,regression_ranges(anchor,y))
        self.assertEqual(result[0],dict(rmse=4.,mae=4.))
        np.testing.assert_array_equal(result[3],proposed)

    def test_absent_or_all_shortlife_and_duplicate_predictions(self):
        for y in [np.arange(100,dtype=float)+100,np.arange(30,dtype=float)]:
            self.compare(y,y+1,y+5,np.zeros(len(y),dtype=bool))
            self.compare(y,y+5,y+1,np.ones(len(y),dtype=bool))


if __name__=='__main__':unittest.main()
