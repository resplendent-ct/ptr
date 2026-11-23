import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import unittest,sys,copy,tempfile,importlib
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).parent))
from robust_training import sam_gradient,group_weights
class Robust(unittest.TestCase):
 def test_sam_uses_second_gradient_and_restores_exact_weights(self):
  p={'w':np.array([1.,-2.])};old=p['w'].copy();g={'w':2*old};seen=[]
  def evaluate():seen.append(p['w'].copy());return {'w':2*p['w'].copy()}
  value=sam_gradient(p,g,evaluate,.05)
  self.assertAlmostEqual(np.linalg.norm(seen[0]-old),.05)
  np.testing.assert_array_equal(p['w'],old)
  np.testing.assert_allclose(value['w'],2*(old+.05*g['w']/np.linalg.norm(g['w'])))
  self.assertFalse(np.array_equal(value['w'],g['w']))
 def test_sam_exception_restores_parent(self):
  p={'w':np.array([1.,2.])};old=p['w'].copy()
  def fail():raise RuntimeError('intentional')
  with self.assertRaises(RuntimeError):sam_gradient(p,{'w':p['w'].copy()},fail,.05)
  np.testing.assert_array_equal(p['w'],old)
 def test_sam_zero_does_not_add_pass_or_mutate(self):
  p={'w':np.ones(2)};g={'w':np.arange(2.)}
  self.assertIs(sam_gradient(p,g,lambda:self.fail('extra pass'),0.),g)
 def fixture(self):
  class Model:
   def __init__(self):self.meta={'target_mean':0.,'target_scale':1.}
   def normalized(self,x):return x
   def forward(self,x):return x,np.zeros((len(x),1))
  return Model(),dict(x=np.arange(8.).reshape(4,2),y=np.array([1.,1.,10.,10.]),groups=np.array(['a','a','b','b']),group_membership_known=True)
 def test_dro_tracks_harder_source_group_without_inference_inputs(self):
  m,d=self.fixture();w=group_weights(m,d,{'mixture':.25,'eta':.01})
  self.assertGreater(w[2],w[0]);self.assertAlmostEqual(w.mean(),1.)
  next_weights=group_weights(m,d,{'mixture':.25,'eta':.01})
  self.assertGreater(next_weights[2],w[2]);self.assertEqual(m.meta['group_dro']['epochs'],2)
 def test_fixed_group_control_matches_uniform_group_mean(self):
  m,d=self.fixture();d['groups']=np.array(['a','a','a','b']);w=group_weights(m,d,{'mixture':1.,'eta':0.})
  self.assertAlmostEqual(w[:3].sum(),w[3:].sum());self.assertAlmostEqual(w.mean(),1.)
 def test_unknown_membership_is_not_invented(self):
  m,d=self.fixture();d.update(groups=None,group_membership_known=False)
  with self.assertRaisesRegex(ValueError,'membership'):group_weights(m,d,{})
  self.assertNotIn('group_dro',m.meta)
 def test_dro_group_rename_and_order_preserve_weights(self):
  m,d=self.fixture();w=group_weights(m,d,{});m2=copy.deepcopy(m);d2={k:v[::-1] if isinstance(v,np.ndarray) else v for k,v in d.items()};d2['groups']=np.where(d2['groups']=='a','z','a')
  a=group_weights(m,d,{});b=group_weights(m2,d2,{})
  np.testing.assert_allclose(a,b[::-1])
 def test_actual_sam_checkpoint_resume_matches_continuous_adam(self):
  from trial_a.model import Model
  rng=np.random.default_rng(9);x=rng.normal(size=(25,4));y=np.arange(25)%2
  m=Model('classification',['a','b','c','d'],['x','y'],x,y,hidden=8,batch_size=8)
  n=copy.deepcopy(m);opts=dict(sam_rho=.05,input_dropout=.1,training_seed=43)
  m.fit(x,y,2,**opts);n.fit(x,y,1,**opts)
  with tempfile.TemporaryDirectory() as t:
   p=Path(t)/'c.npz';n.save(p);n=Model.load(p);n.fit(x,y,1,**opts)
  self.assertEqual(n.meta['steps'],8);self.assertEqual(n.meta['epochs'],2);self.assertEqual(n.meta['seed'],42)
  for group in ('params','first','second'):
   for k,v in getattr(m,group).items():np.testing.assert_array_equal(v,getattr(n,group)[k])
  erm=Model('classification',['a','b','c','d'],['x','y'],x,y,hidden=8,batch_size=8)
  erm.fit(x,y,2,input_dropout=.1,training_seed=43)
  self.assertFalse(np.array_equal(erm.params['w1'],m.params['w1']))
 def test_actual_dro_save_resume_and_real_backbone_updates(self):
  from harness_b_router_v17.model import Model
  from harness_b_router_v17.worker import fit_epoch
  from harness_b_router_v17.engine import COMMON
  rng=np.random.default_rng(5);x=rng.normal(size=(40,4));y=np.arange(40,dtype=float)
  m=Model('regression',['a','b','c','d'],[],x,y,hidden=8,batch_size=8);n=copy.deepcopy(m)
  d=dict(x=x,y=y,groups=np.repeat(['device1','device2'],20),group_membership_known=True)
  p=dict(COMMON,group_dro=dict(mixture=.25,eta=.01),training_seed=43)
  for _ in range(2):fit_epoch(m,d,p)
  fit_epoch(n,d,p)
  with tempfile.TemporaryDirectory() as t:
   f=Path(t)/'c.npz';n.save(f);n=Model.load(f);fit_epoch(n,d,p)
  self.assertEqual(m.meta['steps'],10);self.assertEqual(m.meta['group_dro']['epochs'],2)
  self.assertEqual(m.meta['group_dro'],n.meta['group_dro'])
  for group in ('params','first','second'):
   for k,v in getattr(m,group).items():np.testing.assert_array_equal(v,getattr(n,group)[k])
if __name__=='__main__':unittest.main(verbosity=2)
