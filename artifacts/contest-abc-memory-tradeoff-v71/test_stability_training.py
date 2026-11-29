import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import copy,json,sys,tempfile,unittest,importlib
from pathlib import Path
P=Path(__file__).resolve().parent;ROOT=P.parents[1];sys.path[:0]=[str(P),str(P/'official-sdk')]
import numpy as np
import contest_submission as app
from stability_training import initialize,add_gradient,distance,pair_lookup,draw_pairs
class Stability(unittest.TestCase):
 def model(self):
  from trial_a.model import Model
  rng=np.random.default_rng(1);x=rng.normal(size=(29,4));y=np.arange(29)%2
  return Model('classification',list('abcd'),['x','y'],x,y,hidden=8,batch_size=8),x,y
 def test_reference_does_not_change_function_or_optimizer(self):
  m,x,y=self.model();old=copy.deepcopy(m);initialize(m,.01,'a'*64)
  np.testing.assert_array_equal(old.predict(x),m.predict(x))
  for group in ('params','first','second'):
   for k,v in getattr(old,group).items():np.testing.assert_array_equal(v,getattr(m,group)[k])
  self.assertEqual(distance(m),0.)
  with self.assertRaises(ValueError):initialize(m,.01,'b'*64)
 def test_regularizer_gradient_matches_finite_differences(self):
  m,x,y=self.model();initialize(m,.01,'a'*64);m.params['w1']+=.2;m.params['b2']-=.3
  g={k:np.zeros_like(v) for k,v in m.params.items()};loss=add_gradient(m,g)
  for name,index in [('w1',(0,0)),('b2',(1,))]:
   def value():return add_gradient(m,{k:np.zeros_like(v) for k,v in m.params.items()})
   original=m.params[name][index];m.params[name][index]=original+1e-5;plus=value();m.params[name][index]=original-1e-5;minus=value();m.params[name][index]=original
   self.assertAlmostEqual((plus-minus)/2e-5,g[name][index],places=9)
  self.assertGreater(loss,0)
 def test_tampered_reference_rejected(self):
  m,x,y=self.model();initialize(m,.01,'a'*64);m.meta['l2sp']['reference']['b1'][0]=9.
  with self.assertRaisesRegex(ValueError,'digest'):add_gradient(m,{k:np.zeros_like(v) for k,v in m.params.items()})
 def test_actual_anchored_adam_checkpoint_resume(self):
  m,x,y=self.model();initialize(m,.01,'a'*64);n=copy.deepcopy(m)
  before=app.epoch_snapshot(m,m);m.fit(x,y,1);app.require_epoch_update(m,before);m.fit(x,y,1)
  n.fit(x,y,1)
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'c.npz';n.save(p);n=type(n).load(p);n.fit(x,y,1)
  self.assertEqual(n.meta['l2sp'],m.meta['l2sp']);self.assertEqual(m.meta['steps'],8)
  for group in ('params','first','second'):
   for k,v in getattr(m,group).items():np.testing.assert_array_equal(v,getattr(n,group)[k])
 def test_vectorized_draws_and_rng_state_match_legacy(self):
  groups=np.array(['a']+['b']*17+['c']*3+['d']*201);ids=np.random.default_rng(3).permutation(len(groups));lookup=pair_lookup(groups)
  for seed in range(9):
   a=np.random.default_rng(seed);b=np.random.default_rng(seed)
   expected=np.array([a.choice(np.flatnonzero(groups==groups[i])) for i in ids]);actual=draw_pairs(lookup,ids,b)
   np.testing.assert_array_equal(expected,actual);self.assertEqual(a.bit_generator.state,b.bit_generator.state)
 def test_c_complete_epoch_vectorization_is_bit_identical(self):
  m=app.backend('C').load(ROOT/'cpu-c-guide-20261110-v1/checkpoint.npz')
  rows=[json.loads(l) for l in (ROOT/'cpu-c-guide-20261110-v1/public/train.jsonl').read_text().splitlines()[:1200]];d=app.rows_data(rows,m)
  p=dict(app.plans_for('C',m,d)['condition_capacity'],pair_weight=.3,pair_scope='engine',sample_pairs_with_replacement=1)
  w=importlib.import_module(app.PACKAGES['C']+'.worker');w.migrate(m,d['x'],p);n=copy.deepcopy(m)
  old=w.fit_epoch(m,d,p);new=w.fit_epoch(n,d,dict(p,vectorized_pairs=True));self.assertEqual(old,new)
  self.assertEqual(m.meta,n.meta)
  for group in ('params','first','second'):
   for k,v in getattr(m,group).items():np.testing.assert_array_equal(v,getattr(n,group)[k])
 def test_bc_anchors_update_core_and_survive_save(self):
  for key,pack in [('B','cpu-b-rul-20261110-v1'),('C','cpu-c-guide-20261110-v1')]:
   m=app.backend(key).load(ROOT/pack/'checkpoint.npz');rows=[json.loads(l) for l in (ROOT/pack/'public/train.jsonl').read_text().splitlines()[:500]];d=app.rows_data(rows,m)
   p=app.plans_for(key,m,d)['clean_polish'];w=importlib.import_module(app.PACKAGES[key]+'.worker');w.migrate(m,d['x'],p);initialize(m,.01,'a'*64);previous=app.epoch_snapshot(m,m);w.fit_epoch(m,d,p);app.require_epoch_update(m,previous)
   with tempfile.TemporaryDirectory() as t:
    f=Path(t)/'c.npz';m.save(f);n=type(m).load(f)
   np.testing.assert_array_equal(m.predict(d['x']),n.predict(d['x']));self.assertGreater(distance(n),0.)
if __name__=='__main__':unittest.main(verbosity=2)
