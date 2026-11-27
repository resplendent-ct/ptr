"""Source fitting, gradient, resumed training and prediction invariants."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import sys,copy,json,tempfile,unittest,importlib
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent;ROOT=P.parents[1];sys.path[:0]=[str(P),str(P/'official-sdk')]
import contest_submission as app
import gas_pair as gas
import residual_branch as residual

class Features(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.data={};cls.models={}
  for key,folder in [('A','cpu-a-guide-20261110-v1'),('B','cpu-b-rul-20261110-v1')]:
   model=app.backend(key).load(ROOT/folder/'checkpoint.npz')
   # Pair expansion is eligible only after the capacity stage. Its zero-output
   # migration keeps the original function while providing the right fixture.
   if key=='A':app.expand_a(model,64)
   cls.models[key]=model
   rows=[json.loads(v) for v in (ROOT/folder/'public/train.jsonl').read_text().splitlines()]
   cls.data[key]=app.rows_data(rows,model)
 def initialized(self,key):
  m=copy.deepcopy(self.models[key]);d=self.data[key];plan=app.plans_for(key,m,d)['shape_pair' if key=='A' else 'physical_residual']
  if key=='A':
   m.meta['learning_rate']=plan['learning_rate'];gas.initialize(m,d['x'],d['y'],plan['gas_pair'])
  else:
   importlib.import_module(app.PACKAGES[key]+'.worker').migrate(m,d['x'],plan)
   residual.initialize(m,d['x'],d['y'],plan['residual_branch'])
  return m,plan
 def epoch(self,key,m,plan):
  d=self.data[key]
  if key=='A':m.fit(d['x'],d['y'],1,class_weights=plan['class_weights'],input_dropout=plan['input_dropout'])
  else:importlib.import_module(app.PACKAGES[key]+'.worker').fit_epoch(m,d,plan)
 def test_zero_function_and_inherited_adam(self):
  for key in 'AB':
   old=self.models[key];m,plan=self.initialized(key);x=self.data[key]['x']
   np.testing.assert_allclose(m.predict(x),old.predict(x),rtol=0,atol=1e-10)
   for group in ('params','first','second'):
    for name,a in getattr(old,group).items():np.testing.assert_array_equal(getattr(m,group)[name][tuple(slice(n) for n in a.shape)],a)
   np.testing.assert_array_equal(m.mean[:len(old.mean)],old.mean);np.testing.assert_array_equal(m.scale[:len(old.scale)],old.scale)
 def test_both_backbone_and_extension_train(self):
  for key in 'AB':
   m,plan=self.initialized(key);old=copy.deepcopy(m);snapshot=app.epoch_snapshot(m,old);self.epoch(key,m,plan);app.require_epoch_update(m,snapshot)
   name='pair_theta' if key=='A' else 'residual_w';self.assertFalse(np.array_equal(m.params[name],old.params[name]));self.assertTrue(np.any(m.second[name]>0))
 def test_exact_save_resume(self):
  for key in 'AB':
   m,plan=self.initialized(key);other=copy.deepcopy(m);self.epoch(key,m,plan);self.epoch(key,m,plan);self.epoch(key,other,plan)
   with tempfile.TemporaryDirectory() as tmp:
    p=Path(tmp)/'checkpoint.npz';other.save(p);other=app.backend(key).load(p)
   self.epoch(key,other,plan);self.assertEqual(m.meta,other.meta)
   for group in ('params','first','second'):
    for name,a in getattr(m,group).items():np.testing.assert_array_equal(a,getattr(other,group)[name])
 def test_prediction_order_and_batch_invariance(self):
  for key in 'AB':
   m,plan=self.initialized(key);self.epoch(key,m,plan);x=self.data[key]['x'][::20];pred=m.predict(x)
   np.testing.assert_allclose(m.predict(x[::-1])[::-1],pred,rtol=1e-11,atol=1e-9)
   np.testing.assert_allclose(np.concatenate([m.predict(a[None]) for a in x]),pred,rtol=1e-11,atol=1e-9)
 def test_source_only_pair_references_and_mass(self):
  m,plan=self.initialized('A');d=self.data['A'];state=m.meta['gas_pair'];z=gas.shape(d['x'])
  for c,label in zip(state['centers'],state['labels']):self.assertTrue(np.any(np.all(z[d['y']==state['pair'][label]]==c,axis=1)))
  self.epoch('A',m,plan);_,logits=m.forward(m.normalized(d['x']));base=gas.softmax(logits);out=m.predict(d['x']);pair=state['pair'];other=[i for i in range(6) if i not in pair]
  np.testing.assert_allclose(out[:,pair].sum(1),base[:,pair].sum(1),atol=1e-12);np.testing.assert_allclose(out[:,other],base[:,other],atol=1e-12)
 def test_self_exclusion_and_metric_gradient(self):
  m,plan=self.initialized('A');state=m.meta['gas_pair'];d=self.data['A'];use=np.isin(d['y'],state['pair']);x=d['x'][use];y=(d['y'][use]==state['pair'][1]).astype(int);z=gas.shape(x)
  values,comp,within=gas.scores(z,m,exclude_matches=True,gradient=True);centers=np.asarray(state['centers']);labels=np.asarray(state['labels'])
  for cls,(mask,weights) in enumerate(within):self.assertTrue(np.all(weights[np.all(z[:,None]==centers[None,mask],axis=2)]==0))
  weights=1/np.bincount(y)[y];weights/=weights.sum();_,base=m.forward(m.normalized(x));base=base[:,state['pair']]
  def objective():
   p=gas.softmax(base+gas.scores(z,m,exclude_matches=True));return -float((weights*np.log(np.maximum(p[np.arange(len(y)),y],1e-300))).sum())+.5*state['l2']*float(m.params['pair_theta']@m.params['pair_theta'])
  numeric=[]
  for i in (0,31,95):
   m.params['pair_theta'][i]=1e-6;plus=objective();m.params['pair_theta'][i]=-1e-6;minus=objective();m.params['pair_theta'][i]=0.;numeric.append((plus-minus)/2e-6)
  gas.fit_epoch(m,d['x'],d['y']);grad=m.first['pair_theta']/.1
  # The source example's own reference has zero weight in both analytic and finite differences.
  np.testing.assert_allclose(grad[[0,31,95]],numeric,rtol=1e-4,atol=1e-7)
 def test_corrupt_extension_rejected(self):
  for key in 'AB':
   m,plan=self.initialized(key);name='gas_pair' if key=='A' else 'residual_branch'
   bad=copy.deepcopy(m);bad.meta[name]['steps']=-1
   with self.assertRaises(ValueError):bad.validate()
   bad=copy.deepcopy(m);param='pair_theta' if key=='A' else 'residual_w';bad.second[param].flat[0]=-1.
   with self.assertRaises(ValueError):bad.validate()
   bad=copy.deepcopy(m);bad.params[param].flat[0]=np.nan
   with self.assertRaises(ValueError):bad.validate()
 def test_current_raw_input_only(self):
  m,plan=self.initialized('B');d=self.data['B'];state=m.meta['residual_branch'];self.assertEqual(state['raw_size'],34)
  for forbidden in ('id','bearing','time','history','answer'):self.assertNotIn(forbidden,state)
  with self.assertRaises(ValueError):m.predict(np.zeros((1,35)))

if __name__=='__main__':unittest.main(verbosity=2)
