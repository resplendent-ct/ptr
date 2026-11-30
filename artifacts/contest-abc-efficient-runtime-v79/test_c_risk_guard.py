import unittest
from contest_submission import improves

class RiskGuardTests(unittest.TestCase):
    def test_rmse_improvement_is_not_vetoed_by_nasa(self):
        parent=dict(rmse=49.721151,mae=35.77998,nasa_score=3965409873.945535)
        candidate=dict(rmse=46.39276,mae=32.666475,nasa_score=18398524329.798096)
        for plan in (None,{},dict(reference_reproduction=True),dict(structural_prerequisite=True,reference_reproduction=True)):
            with self.subTest(plan=plan):self.assertTrue(improves('C',candidate,parent,plan))
    def test_rmse_only_accepts_mae_tradeoff(self):
        parent=dict(rmse=49.,mae=35.,nasa_score=4e9)
        self.assertFalse(improves('C',dict(rmse=50.,mae=32.,nasa_score=1.),parent))
        self.assertTrue(improves('C',dict(rmse=46.,mae=36.,nasa_score=1.),parent))
    def test_b_and_c_ignore_other_error_vetoes(self):
        for key in ('B','C'):
            parent=dict(rmse=10.,mae=1.,nasa_score=1.)
            self.assertTrue(improves(key,dict(rmse=9.,mae=8.,nasa_score=1e20),parent))
            self.assertFalse(improves(key,dict(rmse=11.,mae=.1,nasa_score=0.),parent))

    def test_safe_expansion_remains_eligible(self):
        self.assertTrue(improves('C',dict(rmse=46.,mae=32.,nasa_score=3e9),dict(rmse=49.,mae=35.,nasa_score=4e9),dict(reference_reproduction=True)))

if __name__=='__main__':unittest.main()
