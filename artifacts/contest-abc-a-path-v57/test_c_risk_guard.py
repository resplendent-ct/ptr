import unittest
from contest_submission import improves

class RiskGuardTests(unittest.TestCase):
    def test_structural_route_cannot_bypass_nasa(self):
        parent=dict(rmse=49.721151,mae=35.77998,nasa_score=3965409873.945535)
        candidate=dict(rmse=46.39276,mae=32.666475,nasa_score=18398524329.798096)
        for plan in (None,{},dict(reference_reproduction=True),dict(structural_prerequisite=True,reference_reproduction=True)):
            with self.subTest(plan=plan):self.assertFalse(improves('C',candidate,parent,plan))
    def test_safe_expansion_remains_eligible(self):
        self.assertTrue(improves('C',dict(rmse=46.,mae=32.,nasa_score=3e9),dict(rmse=49.,mae=35.,nasa_score=4e9),dict(reference_reproduction=True)))

if __name__=='__main__':unittest.main()
