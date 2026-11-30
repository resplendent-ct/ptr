import copy,tempfile,unittest
from pathlib import Path
import numpy as np
import stage_recovery as sr
from harness_b_router_v17.model import Model

class CalibrationMemoryTests(unittest.TestCase):
 def model(self,model_class=Model):
  x=np.zeros((3,34));y=np.array([0.,1.,2.]);m=model_class('regression',[str(i) for i in range(34)],[],x,y,hidden=4)
  for value in m.params.values():value[:]=0.
  m.params['b2'][:]=25.
  full=dict(meta=copy.deepcopy(m.meta),params={k:v.tolist() for k,v in m.params.items()},shared_sha256={})
  old=dict(gain=[1.]*34,offset=[10.]*34,reference=dict(mean=[0.]*34,scale=[1.]*34),precision=np.eye(34).tolist(),identity_model=full)
  m.params['b2'][:]=100.;entry=sr.remembered_alignment(m,old)
  m.params['b2'][:]=200.;m.meta['input_alignment']=dict(old,offset=[-10.]*34,memories=[entry]);m.validate();return m
 def test_independent_queries_use_frozen_or_current_or_original_weights(self):
  m=self.model();x=np.array([[0.]*34,[10.]*34,[-10.]*34]);p=m.predict(x)
  np.testing.assert_array_equal(p,[26.,201.,101.]);np.testing.assert_array_equal(sr.route_indices(m,x),[-1,0,1])
  np.testing.assert_array_equal(m.predict(x[[2,1,0,2]]),p[[2,1,0,2]])
  m.params['b2']+=20.;np.testing.assert_array_equal(m.predict(x),[26.,221.,101.])
  with tempfile.TemporaryDirectory() as tmp:
   f=Path(tmp)/'checkpoint.npz';m.save(f);n=Model.load(f);np.testing.assert_array_equal(m.predict(x),n.predict(x))
 def test_c_model_preserves_frozen_branch_and_reload(self):
  from harness_c_v6.model import Model as CModel
  m=self.model(CModel);x=np.array([[0.]*34,[10.]*34,[-10.]*34]);p=m.predict(x)
  m.params['b2']+=20.;after=m.predict(x)
  np.testing.assert_array_equal(after[[0,2]],p[[0,2]]);self.assertNotEqual(after[1],p[1])
  with tempfile.TemporaryDirectory() as tmp:
   f=Path(tmp)/'checkpoint.npz';m.save(f);n=CModel.load(f);np.testing.assert_array_equal(after,n.predict(x))
 def test_new_c_head_can_be_added_without_changing_original_reference(self):
  import json
  import contest_submission as app
  import source_compensation as comp
  from harness_c_v6.model import Model as CModel
  from harness_c_v6.worker import migrate
  rng=np.random.default_rng(42);x=rng.normal(size=(240,24));y=np.maximum(0,100+20*x[:,4])
  paths=[json.dumps([['dict','sensors'],['list',i]]) for i in range(21)]+[json.dumps([['dict','settings'],['list',i]]) for i in range(3)]
  m=CModel('regression',paths,[],x,y,hidden=128);migrate(m,x,app.plans_for('C',m)['clean_polish']);before=m.predict(x)
  full=dict(meta=copy.deepcopy(m.meta),params={k:v.tolist() for k,v in m.params.items()},shared_sha256={})
  state=dict(gain=[1.]*24,offset=[-10.]*24,reference=dict(mean=[0.]*24,scale=[1.]*24),precision=np.eye(24).tolist(),identity_model=full)
  memory=sr.remembered_alignment(m,state);memory['offset']=[10.]*24
  m.meta['input_alignment']=dict(state,memories=[memory]);comp.initialize(m,x,y,dict(leaves=31,strength=.1));comp.advance(m);m.validate()
  self.assertGreater(len(m.params),len(full['params']));np.testing.assert_array_equal(m.predict(x),before)
  with tempfile.TemporaryDirectory() as tmp:
   f=Path(tmp)/'checkpoint.npz';m.save(f);n=CModel.load(f);np.testing.assert_array_equal(n.predict(x),before)

 def test_only_memory_queries_skip_ineffective_native_training(self):
  m=self.model();x=np.full((2,34),-10.)
  self.assertFalse(sr.features_and_mask(m,x)[1].any());self.assertEqual(sr.active_plans('B',m,{'risk_continue':{}},{'x':x}),{})
 def test_memory_is_bounded_and_has_no_nested_state(self):
  m=self.model();s=m.meta['input_alignment'];s['memories']*=4
  with self.assertRaisesRegex(ValueError,'count'):m.validate()
  m=self.model();m.meta['input_alignment']['memories'][0]['model']['meta']['input_alignment']={}
  with self.assertRaisesRegex(ValueError,'snapshot'):m.validate()
 def test_invalid_memory_weights_and_shared_geometry_rejected(self):
  m=self.model();m.meta['input_alignment']['memories'][0]['model']['params']['b2']=[float('nan')]
  with self.assertRaises(ValueError):m.validate()
  m=self.model();s=m.meta['input_alignment']['memories'][0]['model'];del s['params']['b2'];s['shared_sha256']['b2']='not-a-digest'
  with self.assertRaisesRegex(ValueError,'Shared memory'):m.validate()

if __name__=='__main__':unittest.main()
