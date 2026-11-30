import copy,tempfile,unittest
from pathlib import Path
import numpy as np
import stage_recovery as sr
import test_stage_memory as memory_tests

class Anchors(unittest.TestCase):
 def model(self):
  m=memory_tests.CalibrationMemoryTests().model();state=m.meta['input_alignment'];prior=state['memories'][0]
  prior['risk_blend']=dict(low=240.,high=120.*2**(21/16),fraction=.1)
  state['risk_blend']=dict(low=240.,high=120.*2**(21/16),fraction=.1);state['risk_anchor']=sr.alignment_id(prior)
  m.validate();return m
 def test_previous_calibration_anchor_is_frozen_query_independent_and_portable(self):
  m=self.model();x=np.array([[0.]*34,[10.]*34,[-10.]*34]);p=m.predict(x)
  np.testing.assert_allclose(p,[26.,50.25,33.5],rtol=0,atol=1e-12)
  np.testing.assert_array_equal(m.predict(x[[2,1,0,2]]),p[[2,1,0,2]])
  m.params['b2']+=20.;after=m.predict(x);np.testing.assert_array_equal(after[[0,2]],p[[0,2]])
  self.assertAlmostEqual(after[1]-p[1],2.)
  with tempfile.TemporaryDirectory() as tmp:
   path=Path(tmp)/'checkpoint.npz';m.save(path);n=type(m).load(path);np.testing.assert_array_equal(after,n.predict(x))
 def test_missing_and_cyclic_anchor_rejected(self):
  m=self.model();m.meta['input_alignment']['risk_anchor']='missing'
  with self.assertRaisesRegex(ValueError,'anchor'):m.validate()
  m=self.model();e=m.meta['input_alignment']['memories'][0];e['risk_anchor']=sr.alignment_id(e)
  with self.assertRaisesRegex(ValueError,'anchor'):m.validate()
 def test_bounded_memory_never_leaves_dangling_dependencies(self):
  entries=[dict(gain=[1.],offset=[float(i)],risk_blend=dict(low=30.,high=240.,fraction=0.)) for i in range(4)]
  for i in range(3):entries[i]['risk_anchor']=sr.alignment_id(entries[i+1])
  kept=sr.bounded_memories(entries);self.assertEqual(len(kept),3)
  self.assertNotIn(sr.alignment_id(entries[0]),[sr.alignment_id(e) for e in kept])
  sr.validate_anchors(dict(gain=[1.],offset=[10.],memories=kept))
 def test_legacy_memory_predictions_remain_unchanged(self):
  m=memory_tests.CalibrationMemoryTests().model();x=np.array([[0.]*34,[10.]*34,[-10.]*34])
  np.testing.assert_array_equal(m.predict(x),[26.,201.,101.])

if __name__=='__main__':unittest.main()
