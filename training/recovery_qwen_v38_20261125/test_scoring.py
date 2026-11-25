import unittest
import scoring as s
class ScoreTests(unittest.TestCase):
 def test_loss_and_accuracy_direction(self):
  self.assertAlmostEqual(s.gain(6,10,2,False),.5);self.assertAlmostEqual(s.gain(.8,.7,.9,True),.5)
 def test_missing_reference_gap_not_fabricated(self):
  self.assertIsNone(s.gain(1,1,1,False));self.assertIsNone(s.gain(1,1,2,False));self.assertEqual(s.aggregate([None,None])['coverage'],0)
 def test_clip_after_averaging(self):
  r=s.aggregate([-1,3]);self.assertEqual(r['mean_clipped'],1.);self.assertEqual(r['worst_clipped'],0)
  self.assertEqual(s.aggregate([-2,.5])['mean_clipped'],0.)
 def test_recovery_before_training_and_censoring(self):
  rows=[dict(stage='shift',round=3,before={'mae':10},after={'mae':10},proxy_reference={'mae':10}),dict(stage='other',round=4,before={'mae':20},after={'mae':15},proxy_reference={'mae':10})]
  r=s.recoveries(rows,'mae',False);self.assertEqual(r[0]['recovered_after_rounds'],0);self.assertTrue(r[1]['censored'])
if __name__=='__main__':unittest.main()
