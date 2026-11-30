import unittest,copy,tempfile,hashlib
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import stage_recovery as sr
import adaptive_policy as ap
import continuation_policy as cp

class EfficiencyTests(unittest.TestCase):
 def setUp(self):
  x=np.arange(24,dtype=float).reshape(8,3);self.data=dict(x=x,y=np.arange(8.));self.projection=cp.projection(self.data,self.data)
 def test_same_projection_reuses_statistics(self):
  first=ap.diagnose('B',self.data,self.data,{'rmse':5},[])
  history=[dict(projection=self.projection,diagnosis=first,parent_validation={'rmse':5})]
  with patch.object(ap,'_signature',side_effect=AssertionError('Unnecessary recomputation')):
   result=ap.diagnose('B',self.data,self.data,{'rmse':5},history,projection=self.projection)
  self.assertTrue(result['signature_reused']);self.assertEqual(result['projection_signature'],first['projection_signature'])
 def test_no_gain_budget_reopens_on_projection_change(self):
  plans={f:dict(max_epochs=6) for f in ('a','b','c')}
  records=[dict(round=i+1,family=f,parent_sha256='p',projection=self.projection,plan_sha256=cp.plan_digest(plans[f]),training=dict(epochs=6,best_epoch=0,search_complete=True,parent={'rmse':50},selected={'rmse':50},seconds=1)) for i,f in enumerate(('a','b'))]
  policy=cp.assessment('C','p',self.projection,plans,records,60)
  result=ap.enrich('C',policy,records,{},SimpleNamespace(meta={}))
  self.assertTrue(result['bounded_no_gain_budget_exhausted']);self.assertEqual(result['eligible_routes'],[])
  changed=dict(self.projection,train_sha256='new')
  policy=cp.assessment('C','p',changed,plans,records,60)
  result=ap.enrich('C',policy,records,{},SimpleNamespace(meta={}))
  self.assertFalse(result['bounded_no_gain_budget_exhausted']);self.assertTrue(result['eligible_routes'])
 def test_multiclass_identity_reference_and_reload(self):
  from trial_a.model import Model
  x=np.array([[0.]*4,[1.]*4,[-1.]*4]);y=np.array([0,1,0]);m=Model('classification',['a','b','c','d'],['a','b'],x,y,hidden=4)
  ref=m.predict(x[:1]);full=dict(meta=copy.deepcopy(m.meta),params={k:v.tolist() for k,v in m.params.items()},shared_sha256={})
  m.meta['input_alignment']=dict(gain=[1.]*4,offset=[-1.]*4,reference=dict(mean=[0.]*4,scale=[1.]*4),precision=np.eye(4).tolist(),identity_model=full)
  m.params['b2'][0]+=.1;m.validate();p=m.predict(x[:2]);np.testing.assert_array_equal(p[:1],ref);self.assertFalse(np.array_equal(p[0],p[1]))
  np.testing.assert_array_equal(m.predict(x[[1,0,1]]),p[[1,0,1]])
  self.assertEqual(sr.active_plans('A',m,{'train':{}},{'x':x[:1]}),{})
  with tempfile.TemporaryDirectory() as tmp:
   f=Path(tmp)/'checkpoint.npz';m.save(f);n=Model.load(f);np.testing.assert_array_equal(n.predict(x[:2]),p)
 def test_shared_reference_parameters_are_checked(self):
  from harness_b_router_v17.model import Model
  x=np.zeros((3,4));y=np.arange(3.);m=Model('regression',['a','b','c','d'],[],x,y,hidden=4)
  full=dict(meta=copy.deepcopy(m.meta),params={k:m.params[k].tolist() for k in ('w1','b1','b2')},shared_sha256={'w2':hashlib.sha256(m.params['w2'].tobytes()).hexdigest()})
  m.meta['input_alignment']=dict(gain=[1.]*4,offset=[-1.]*4,reference=dict(mean=[0.]*4,scale=[1.]*4),precision=np.eye(4).tolist(),identity_model=full)
  m.validate();m.params['w2']+=.1
  with self.assertRaisesRegex(ValueError,'Shared reference'):m.validate()

class RiskBlendTests(unittest.TestCase):
 def model(self):
  from harness_b_router_v17.model import Model
  x=np.zeros((3,4));y=np.array([0.,1.,2.]);m=Model('regression',['a','b','c','d'],[],x,y,hidden=4)
  for value in m.params.values():value[:]=0.
  m.params['b2'][:]=25.
  full=dict(meta=copy.deepcopy(m.meta),params={k:v.tolist() for k,v in m.params.items()},shared_sha256={})
  m.params['b2'][:]=200.
  m.meta['input_alignment']=dict(gain=[1.]*4,offset=[-1.]*4,reference=dict(mean=[0.]*4,scale=[1.]*4),precision=np.eye(4).tolist(),identity_model=full,risk_blend=dict(low=120.,high=240.,fraction=.05))
  m.validate();return m
 def test_guarded_blend_is_live_and_query_independent(self):
  m=self.model();x=np.array([[0.]*4,[1.]*4]);p=m.predict(x)
  np.testing.assert_allclose(p,[26.,34.75],rtol=0,atol=1e-12)
  np.testing.assert_array_equal(m.predict(x[[1,0,1]]),p[[1,0,1]])
  m.params['b2'][:]=220.;self.assertGreater(m.predict(x)[1],p[1]);self.assertEqual(m.predict(x)[0],p[0])
  with tempfile.TemporaryDirectory() as tmp:
   f=Path(tmp)/'checkpoint.npz';m.save(f);n=type(m).load(f);np.testing.assert_array_equal(m.predict(x),n.predict(x))
 def test_high_predictions_skip_reference_forward(self):
  m=self.model();m.params['b2'][:]=600.
  with patch.object(sr,'reference_model',side_effect=AssertionError('Unneeded second forward')):
   np.testing.assert_array_equal(m.predict(np.ones((1,4))),[601.])
 def test_refined_grid_is_fixed_bounded_and_keeps_legacy_order(self):
  grid=sr.risk_configurations()
  self.assertEqual(len(grid),1072)
  self.assertEqual(grid[0],None)
  self.assertEqual(grid[1:28],[dict(low=lo,high=hi,fraction=f) for lo in (30.,120.,240.) for hi in (240.,500.,750.) for f in (0.,.03,.05)])
  self.assertEqual(len({tuple(sorted(c.items())) for c in grid[1:]}),1071)
  m=self.model();m.meta['input_alignment']['risk_blend']['high']=240.*2**.25
  m.validate();x=np.array([[0.]*4,[1.]*4]);p=m.predict(x)
  with tempfile.TemporaryDirectory() as tmp:
   f=Path(tmp)/'checkpoint.npz';m.save(f);n=type(m).load(f);np.testing.assert_array_equal(p,n.predict(x))
  m.meta['input_alignment']['risk_blend']['high']=281.123
  with self.assertRaises(ValueError):m.validate()

 def test_blend_limits_are_enforced(self):
  m=self.model();m.meta['input_alignment']['risk_blend']['fraction']=.9
  with self.assertRaises(ValueError):m.validate()

if __name__=='__main__':unittest.main()
