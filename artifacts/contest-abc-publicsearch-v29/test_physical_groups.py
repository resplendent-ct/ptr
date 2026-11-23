"""Regression coverage for the platform's singleton-bearing diagnosis."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import sys,copy,json,unittest,importlib
from pathlib import Path
P=Path(__file__).resolve().parent;ROOT=P.parents[1];sys.path[:0]=[str(P),str(P/'official-sdk')]
import numpy as np
import contest_submission as app
class Groups(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.models={};cls.rows={}
  for key,package in [('B','cpu-b-rul-20261110-v1'),('C','cpu-c-guide-20261110-v1')]:
   cls.models[key]=app.backend(key).load(ROOT/package/'checkpoint.npz')
   cls.rows[key]=[json.loads(l) for l in (ROOT/package/'public/train.jsonl').read_text().splitlines()]
 def data(self,key,rows=None):return app.rows_data(rows or self.rows[key],self.models[key])
 def test_bearing_membership_is_not_singleton(self):
  d=self.data('B');names,counts=np.unique(d['groups'],return_counts=True)
  self.assertEqual(len(names),9);self.assertEqual(sorted(counts.tolist()),sorted([123,161,158,491,161,533,2538,2496,371]))
  w=importlib.import_module(app.PACKAGES['B']+'.worker');pair=w.time_pair_indices(d['groups'],d['y'],120.,np.random.default_rng(4))
  np.testing.assert_array_equal(d['groups'],d['groups'][pair]);self.assertGreater(np.mean(pair!=np.arange(len(pair))),.9)
  self.assertLessEqual(float(abs(d['y']-d['y'][pair]).max()),120.)
 def test_missing_or_partial_membership_has_explicit_fallback(self):
  for key in ('B','C'):
   for partial in (False,True):
    rows=copy.deepcopy(self.rows[key][:200])
    for r in rows[:1] if partial else rows:r.pop('meta',None)
    d=self.data(key,rows);self.assertIsNone(d['groups']);self.assertFalse(d['group_membership_known'])
    self.assertNotIn('bearing_pairs',app.plans_for(key,self.models[key],d))
 def test_engine_ids_include_subset(self):
  rows=copy.deepcopy(self.rows['C'][:2]);rows[0]['meta'].update(source_subset='FD001',unit=1);rows[1]['meta'].update(source_subset='FD002',unit=1)
  self.assertEqual(len(np.unique(self.data('C',rows)['groups'])),2)
 def test_projection_tracks_partitions_not_group_names_or_row_ids(self):
  d=self.data('B');v={k:x for k,x in d.items()};a=app.policy.projection(d,d)
  v['groups']=np.char.add('rename-',d['groups']);v['ids']=['anonymous']*len(d['ids'])
  self.assertEqual(app.policy.projection(v,v),a)
  v['groups']=v['groups'].copy();v['groups'][0]=v['groups'][-1]
  self.assertNotEqual(app.policy.projection(v,v),a)
 def test_pair_route_requires_real_groups_and_updates_inherited_weights(self):
  d=self.data('B');model=copy.deepcopy(self.models['B']);plan=app.plans_for('B',model,d)['physical_residual']
  worker=importlib.import_module(app.PACKAGES['B']+'.worker');worker.migrate(model,d['x'],plan)
  from residual_branch import initialize
  initialize(model,d['x'],d['y'],plan['residual_branch']);before=app.epoch_snapshot(model,model)
  plan.update(pair_weight=.2,pair_local_minutes=120.)
  worker.fit_epoch(model,d,plan);check=app.require_epoch_update(model,before)
  self.assertTrue(check['inherited_parameter_tensors_changed']);self.assertGreater(abs(model.params['residual_w']).max(),0.)
  missing=dict(d,groups=None,group_membership_known=False)
  with self.assertRaisesRegex(ValueError,'membership'):worker.fit_epoch(model,missing,plan)
 def test_c_ungrouped_fallback_and_grouped_rejection(self):
  d=self.data('C',self.rows['C'][:300]);missing=dict(d,groups=None,group_membership_known=False)
  model=copy.deepcopy(self.models['C']);plan=app.plans_for('C',model,d)['clean_polish'];worker=importlib.import_module(app.PACKAGES['C']+'.worker')
  worker.migrate(model,d['x'],plan);before=app.epoch_snapshot(model,model);worker.fit_epoch(model,missing,plan);app.require_epoch_update(model,before)
  plan['pair_weight']=.2
  with self.assertRaisesRegex(ValueError,'membership'):worker.fit_epoch(model,missing,plan)
if __name__=='__main__':unittest.main(verbosity=2)
