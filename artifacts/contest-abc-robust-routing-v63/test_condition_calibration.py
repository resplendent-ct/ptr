import unittest,copy,json
from types import SimpleNamespace
import numpy as np
import condition_calibration as cc
import stage_recovery as sr
import adaptive_policy as ap

class ConditionalCalibrationTests(unittest.TestCase):
 def setUp(self):
  rng=np.random.default_rng(1831);self.x=rng.normal(size=(2400,24));self.x[:,21:]=np.repeat(np.eye(6,3)*20+np.arange(6)[:,None]*7,400,axis=0)+rng.normal(0,.01,(2400,3));self.y=np.tile(np.arange(400.),6)
  self.data=dict(x=self.x,y=self.y);paths=[json.dumps([['key','sensors' if k<21 else 'settings'],['index',k if k<21 else k-21]]) for k in range(24)]
  self.model=SimpleNamespace(meta=dict(paths=paths,task='regression'));reference=dict(x=np.repeat(self.x,2,axis=0),y=np.repeat(self.y,2));self.ref=ap.diagnose('C',reference,self.data,{'rmse':1},[]);cc.add_signature(self.model,reference,self.ref,[]);self.history=[dict(diagnosis=self.ref)]
 def proposal(self):
  geometry=self.ref['projection_signature']['training']['condition_calibration']['geometry'];labels=cc.labels(self.x,geometry);offset=np.zeros((6,24));offset[:,:21]=np.random.default_rng(81).uniform(-1.2,1.2,(6,21));changed=dict(x=self.x+offset[labels],y=self.y)
  diag=ap.diagnose('C',changed,changed,{'rmse':2},self.history);cc.add_signature(self.model,changed,diag,self.history)
  plans=cc.offer('C',self.model,{'clean_polish':{}},diag,self.history)
  return changed,plans['sensor_recalibration']['_input_alignment']
 def test_fits_source_map_without_mutating_reference(self):
  before=copy.deepcopy(self.ref);changed,state=self.proposal();self.assertEqual(before,self.ref)
  np.testing.assert_allclose(cc.apply_entry(changed['x'],state),self.x,rtol=1e-10,atol=1e-10)
  idx=[91,300,91,1000];np.testing.assert_array_equal(cc.apply_entry(changed['x'][idx],state),cc.apply_entry(changed['x'],state)[idx]);self.model.meta['input_alignment']=state;sr.validate(self.model)
 def test_target_shift_rejected(self):
  changed,state=self.proposal();changed['y']=self.y+200;diag=ap.diagnose('C',changed,changed,{'rmse':2},self.history);cc.add_signature(self.model,changed,diag,self.history)
  self.assertNotIn('sensor_recalibration',cc.offer('C',self.model,{'clean_polish':{}},diag,self.history))
 def test_maps_have_distinct_memory_identity(self):
  _,a=self.proposal();b=copy.deepcopy(a);b['conditional']['offset'][0][0]+=.1
  self.assertNotEqual(sr.alignment_id(a),sr.alignment_id(b));self.assertFalse(sr.same_alignment(a,b));self.assertTrue(sr.same_alignment(a,copy.deepcopy(a)))
  legacy={k:v for k,v in a.items() if k!='conditional'};self.assertFalse(sr.same_alignment(a,legacy))
 def test_existing_global_calibration_never_gets_conditional_replacement(self):
  offset=np.zeros(24);offset[:21]=.3;changed=dict(x=np.repeat(self.x+offset,2,axis=0),y=np.repeat(self.y,2))
  diag=ap.diagnose('C',changed,changed,{'rmse':2},self.history);cc.add_signature(self.model,changed,diag,self.history)
  plans={'clean_polish':{}};state=sr.offer('C',self.model,plans,diag,self.history)['sensor_recalibration']['_input_alignment']
  self.model.meta['input_alignment']=state
  self.assertNotIn('sensor_recalibration',sr.offer('C',self.model,plans,diag,self.history))
  self.assertNotIn('sensor_recalibration',cc.offer('C',self.model,plans,diag,self.history))
 def test_corrupt_maps_rejected(self):
  _,state=self.proposal()
  for kind in ('shape','scale','settings','ambiguous'):
   s=copy.deepcopy(state)
   if kind=='shape':s['conditional']['gain'].pop()
   elif kind=='scale':s['conditional']['gain'][0][0]=-1
   elif kind=='settings':s['conditional']['offset'][0][21]=1
   else:s['gain'][0]=1.2
   self.model.meta['input_alignment']=s
   with self.assertRaises(ValueError):sr.validate(self.model)

if __name__=='__main__':unittest.main()
