import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import sys,copy,json,tempfile,unittest
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent;ROOT=P.parents[1];sys.path[:0]=[str(P),str(P/'official-sdk')]
import contest_submission as app,gas_experts as expert

class Experts(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  reference=json.loads((ROOT/'output/continuation_ab_v11_20261120/final-rounds/results.json').read_text())['datasets']['A']
  cls.parent=app.backend('A').load(reference['selected_checkpoint'])
  cls.data=app.rows_data([json.loads(l) for l in (ROOT/'cpu-a-guide-20261110-v1/public/train.jsonl').read_text().splitlines()],cls.parent)
 def initialized(self):
  m=copy.deepcopy(self.parent);m.meta['learning_rate']=.0001;expert.initialize(m,self.data['x'],self.data['y'],{'alpha':1.,'ramp_epochs':8});return m
 def test_zero_fusion_preserves_parent_parameters_scalers_and_adam(self):
  m=self.initialized();np.testing.assert_allclose(m.predict(self.data['x']),self.parent.predict(self.data['x']),rtol=0,atol=1e-12)
  for group in ('params','first','second'):
   for k,v in getattr(self.parent,group).items():np.testing.assert_array_equal(v,getattr(m,group)[k])
  np.testing.assert_array_equal(m.mean,self.parent.mean);np.testing.assert_array_equal(m.scale,self.parent.scale)
 def test_source_ridge_objective_and_damped_continuation(self):
  m=self.initialized();d=self.data;loss1=expert.fit_epoch(m,d['x'],d['y']);previous={k:m.params[k].copy() for k in ('shape_coef','toluene_coef')};loss2=expert.fit_epoch(m,d['x'],d['y']);self.assertLess(loss2,loss1)
  for k,v in previous.items():np.testing.assert_allclose(m.params[k],1.5*v,rtol=1e-12,atol=1e-12)
  self.assertEqual(m.meta['gas_experts']['shape_coef']['steps'],2)
 def test_backbone_and_both_heads_update(self):
  m=self.initialized();before=copy.deepcopy(m);snapshot=app.epoch_snapshot(m,before);m.fit(self.data['x'],self.data['y'],1);app.require_epoch_update(m,snapshot)
  for k in ('shape_coef','toluene_coef'):self.assertTrue(np.any(m.params[k]!=0))
 def test_exact_resumed_training_and_batch_invariance(self):
  m=self.initialized();a=copy.deepcopy(m);x,y=self.data['x'],self.data['y'];m.fit(x,y,2);a.fit(x,y,1)
  with tempfile.TemporaryDirectory() as t:
   p=Path(t)/'m.npz';a.save(p);a=app.backend('A').load(p)
  a.fit(x,y,1);self.assertEqual(m.meta,a.meta)
  for k in m.params:np.testing.assert_array_equal(m.params[k],a.params[k])
  x=x[::23];p=m.predict(x);np.testing.assert_allclose(np.concatenate([m.predict(v[None]) for v in x]),p,rtol=1e-10,atol=1e-10);np.testing.assert_allclose(m.predict(x[::-1])[::-1],p,rtol=1e-10,atol=1e-10)
 def test_changed_source_recomputes_fit_without_replacing_references(self):
  m=self.initialized();x,y=self.data['x'],self.data['y'];expert.fit_epoch(m,x,y);prior=copy.deepcopy(m.meta['gas_experts']);weights=m.params['shape_coef'].copy();expert.fit_epoch(m,x[::2],y[::2]);self.assertEqual(len(m._expert_fit_cache),4);self.assertFalse(np.array_equal(weights,m.params['shape_coef']))
  for k in prior:
   for f in ('mean','scale','centers'):self.assertEqual(prior[k][f],m.meta['gas_experts'][k][f])
 def test_corrupt_state_rejected(self):
  for field,value in [('steps',-1),('gamma',float('nan')),('alpha',0.),('strength',2.),('scale',[0.]*96)]:
   m=self.initialized();m.meta['gas_experts']['shape_coef'][field]=value
   with self.assertRaises(ValueError):m.validate()

if __name__=='__main__':unittest.main(verbosity=2)
