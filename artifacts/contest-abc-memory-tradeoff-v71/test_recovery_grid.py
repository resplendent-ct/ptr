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
            bands=regression_ranges(q,target)
            allowed=score['mae']<before['mae']-.001 and score['rmse']<=before['rmse']+1e-9 and short_life_preserved(bands,ranges,.03)
            a=next((r for r in bands if r['lower']==0),None);b=next((r for r in ranges if r['lower']==0),None)
            allowed=allowed and ((a is None and b is None) or (a is not None and b is not None and a['mae']<=b['mae']*1.03+1e-9))
            if allowed:
                feasible+=1
                if best is None or score['mae']<best['mae']:best=score;chosen=cfg;chosen_anchor=name;prediction=q.copy()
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

    def test_absent_or_all_shortlife_and_duplicate_predictions(self):
        for y in [np.arange(100,dtype=float)+100,np.arange(30,dtype=float)]:
            self.compare(y,y+1,y+5,np.zeros(len(y),dtype=bool))
            self.compare(y,y+5,y+1,np.ones(len(y),dtype=bool))


if __name__=='__main__':unittest.main()
