import unittest,copy,tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import stage_recovery as sr
import adaptive_policy as ap
import continuation_policy as cp

class StageRecoveryTests(unittest.TestCase):
 def setUp(self):
  self.rng=np.random.default_rng(812);self.x=self.rng.normal(size=(600,4));self.y=np.arange(600.)
  self.data=dict(x=self.x,y=self.y)
  self.model=SimpleNamespace(meta=dict(paths=['a','b','c','d']))
  self.plans={'risk_continue':dict(learning_rate=.001,max_epochs=8,min_epochs=4,patience=4)}
  self.reference=ap.diagnose('B',self.data,self.data,{'mae':1},[])
  self.history=[dict(diagnosis=self.reference)]
 def offer(self,x):
  d=dict(x=x,y=self.y);diagnosis=ap.diagnose('B',d,d,{'mae':2},self.history)
  return sr.offer('B',self.model,self.plans,diagnosis,self.history)
 def test_identity_adds_no_route(self):self.assertNotIn('sensor_recalibration',self.offer(self.x))
 def test_affine_restores_and_is_query_independent(self):
  changed=self.x*np.array([1.15,.9,1.1,1.])+np.array([.1,-.2,0,.05])
  plans=self.offer(changed);state=plans['sensor_recalibration']['_input_alignment']
  self.model.meta['input_alignment']=state;sr.validate(self.model)
  np.testing.assert_allclose(changed*np.asarray(state['gain'])+state['offset'],self.x,rtol=1e-12,atol=1e-12)
  np.testing.assert_array_equal(sr.apply(self.model,changed[[4,1,4]]),sr.apply(self.model,changed)[[4,1,4]])
  # Return to the source domain offers identity calibration, not a second
  # compounded inverse of the preceding map.
  self.assertNotIn('sensor_recalibration',self.offer(self.x))
 def test_response_alarm_cannot_make_identity_mapping_effective(self):
  self.model.meta['input_alignment']=self.offer(self.x*1.2)['sensor_recalibration']['_input_alignment']
  diagnosis=ap.diagnose('B',self.data,self.data,{'mae':500},self.history);diagnosis['response_risk_increased']=True
  self.assertNotIn('sensor_recalibration',sr.offer('B',self.model,self.plans,diagnosis,self.history))
 def test_shape_change_rejected(self):self.assertNotIn('sensor_recalibration',self.offer(self.x**2))
 def test_without_prior_training_no_calibration(self):
  self.history=[];self.assertNotIn('sensor_recalibration',self.offer(self.x*1.2))
 def test_target_shift_rejected(self):
  self.y+=500;self.assertNotIn('sensor_recalibration',self.offer(self.x*1.2))
 def test_corrupt_alignment_rejected(self):
  for gain in ([1,1],[-1,1,1,1],[float('nan')]*4):
   self.model.meta['input_alignment']=dict(gain=gain,offset=[0]*4)
   with self.assertRaises(ValueError):sr.validate(self.model)
 def test_old_domain_failure_does_not_rank_new_domain(self):
  shifted=dict(x=self.x+1,y=self.y);diagnosis=ap.diagnose('B',shifted,shifted,{'mae':2},[])
  plans={'a':dict(max_epochs=2),'b':dict(max_epochs=2)}
  projection=cp.projection(shifted,shifted)
  old=dict(family='a',diagnosis=self.reference,projection=cp.projection(self.data,self.data),round=1,
      training=dict(epochs=2,best_epoch=0,seconds=1,parent={'mae':1},selected={'mae':1}))
  assessment=cp.assessment('B','p',projection,plans,[old],60)
  result=ap.enrich('B',assessment,[old],diagnosis,self.model)
  self.assertEqual(result['eligible_routes'],['a','b']);self.assertEqual(result['route_evidence']['a']['trials'],0)

class IdentityAnchorTests(unittest.TestCase):
 def test_c_reference_survives_updates_and_reload(self):
  from harness_c_v6.model import Model
  x=np.array([[0.]*4,[1.]*4,[-1.]*4]);y=np.array([10.,12.,8.])
  m=Model('regression',['a','b','c','d'],[],x,y,hidden=4)
  reference=m.predict(x[:1]).copy()
  m.meta['input_alignment']=dict(gain=[1.]*4,offset=[-1.]*4,
      reference=dict(mean=[0.]*4,scale=[1.]*4),precision=np.eye(4).tolist(),
      identity_backbone={name:m.params[name].tolist() for name in ('w1','b1','w2','b2')})
  m.params['b2']+=.1;m.validate()
  mixed=m.predict(x[:2]);np.testing.assert_array_equal(mixed[:1],reference)
  self.assertNotEqual(mixed[0],mixed[1])
  np.testing.assert_array_equal(m.predict(x[[1,0,1]]),mixed[[1,0,1]])
  with tempfile.TemporaryDirectory() as folder:
   p=Path(folder)/'checkpoint.npz';m.save(p);loaded=Model.load(p)
   np.testing.assert_array_equal(loaded.predict(x[:2]),mixed)

if __name__=='__main__':unittest.main()
