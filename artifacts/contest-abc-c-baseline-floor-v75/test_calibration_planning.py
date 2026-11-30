import copy,json,unittest
from adaptive_policy import compact_context

class CalibrationPlanningTests(unittest.TestCase):
 def context(self,eligible):
  return dict(dataset='B',round=2,parent_validation={'mae':500.},rule='Keep all promotion gates.',plans={'sensor_recalibration':dict(strategy='clean_polish',learning_rate=1e-9,max_epochs=2,_input_alignment={'private_training_statistics':[91237.567]}),'risk_continue':dict(strategy='clean_polish',learning_rate=2e-6)},continuation_policy=dict(eligible_routes=eligible,retain_allowed=False,status='unmeasured_routes_available',route_seconds={x:60. for x in eligible},diagnosis={},route_evidence={}),previous_experiments=[])
 def test_calibration_semantics_exposed_without_mutating_training(self):
  c=self.context(['sensor_recalibration','risk_continue']);original=copy.deepcopy(c);r=compact_context(c)
  self.assertEqual(c,original)
  self.assertEqual(r['continuation_policy']['recommended_first_probe'],'sensor_recalibration')
  self.assertEqual(r['plans']['sensor_recalibration']['strategy'],'source_only_affine_recalibration_then_inherited_adam')
  self.assertNotIn('private_training_statistics',json.dumps(r));self.assertNotIn('91237.567',json.dumps(r))
  self.assertEqual(r['continuation_policy']['eligible_routes'],original['continuation_policy']['eligible_routes'])
 def test_ineligible_calibration_not_recommended_or_exposed(self):
  r=compact_context(self.context(['risk_continue']))
  self.assertNotIn('sensor_recalibration',r['plans']);self.assertNotIn('recommended_first_probe',r['continuation_policy'])
 def test_no_calibration_keeps_ordinary_route_description(self):
  r=compact_context(self.context(['risk_continue']))
  self.assertEqual(r['plans']['risk_continue'],dict(strategy='clean_polish',learning_rate=2e-6))

if __name__=='__main__':unittest.main()
