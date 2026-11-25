import copy,tempfile,unittest
from pathlib import Path
import numpy as np
import stage_recovery as sr
import test_stage_efficiency as fixtures

class SourceFloorTests(unittest.TestCase):
 def model(self):
  m=fixtures.RiskBlendTests().model()
  m.meta['input_alignment']['identity_model']['params']['b2']=[-1.]
  m.meta['input_alignment']['risk_blend'].update(floor=15.,fraction=.0625)
  m.validate();return m
 def test_source_floor_only_changes_protected_active_queries(self):
  m=self.model();x=np.array([[0.]*4,[1.]*4]);p=m.predict(x)
  np.testing.assert_allclose(p,[0.,15.+.0625*(201.-15.)],rtol=0,atol=1e-12)
  np.testing.assert_array_equal(m.predict(x[[1,0,1]]),p[[1,0,1]])
  m.params['b2'][:]=600.;np.testing.assert_array_equal(m.predict(x),[0.,601.])
 def test_floor_reload_and_frozen_memory_preserve_predictions(self):
  m=self.model();state=m.meta['input_alignment'];entry=sr.remembered_alignment(m,state)
  state['memories']=[entry];state['offset']=[-2.]*4;m.params['b2'][:]=220.;m.validate()
  x=np.array([[0.]*4,[1.]*4,[2.]*4]);p=m.predict(x)
  np.testing.assert_allclose(p,[0.,26.625,27.875],rtol=0,atol=1e-12)
  with tempfile.TemporaryDirectory() as folder:
   f=Path(folder)/'checkpoint.npz';m.save(f);loaded=type(m).load(f)
   np.testing.assert_array_equal(loaded.predict(x),p)
   np.testing.assert_array_equal(loaded.predict(x[[2,1,0,1]]),p[[2,1,0,1]])
 def test_corrupt_floor_or_unsupported_fraction_is_rejected(self):
  for floor in (-1,31,float('nan'),float('inf'),True):
   m=self.model();m.meta['input_alignment']['risk_blend']['floor']=floor
   with self.assertRaises(ValueError):m.validate()
  m=self.model();m.meta['input_alignment']['risk_blend'].pop('floor')
  with self.assertRaises(ValueError):m.validate()
 def test_new_grid_keeps_every_old_choice_and_is_bounded(self):
  old=sr.risk_configurations();new=sr.risk_configurations(15.)
  self.assertEqual(new[:len(old)],old);self.assertEqual(len(new),199)
  self.assertTrue(all(c['floor']==15. for c in new[100:]))
 def test_floor_fits_only_training_targets_and_requires_support(self):
  import contest_submission as app
  for count,expected in ((32,7.),(31,None)):
   m=self.model();m.meta['input_alignment']['reference']['rows']=count
   tr=dict(x=np.ones((count,4)),y=np.full(count,7.));val=dict(x=np.ones((3,4)),y=np.full(3,27.))
   plan={'_input_alignment':copy.deepcopy(m.meta['input_alignment'])};plan['_input_alignment'].pop('identity_model')
   def base(key,native,training,validation,plan,directory,seconds,**kwargs):
    kwargs['candidate_measure'](native)
    return dict(best_epoch=0)
   result=sr.execute('B',m,tr,val,plan,Path('/unused'),1,base=base,measure=app.measure,load=None,write_json=lambda *args:None)
   self.assertEqual(result['risk_preservation_search']['source_floor'],expected)
   self.assertEqual(result['risk_preservation_search']['source_floor_rows'],count)

if __name__=='__main__':unittest.main()
