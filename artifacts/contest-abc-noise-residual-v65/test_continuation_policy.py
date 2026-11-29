"""Regression tests for premature stopping and phase-specific eligibility."""
import copy
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import sys
sys.path[:0]=[str(Path(__file__).parent),str(Path(__file__).parent/'official-sdk')]
import numpy as np
import continuation_policy as p
import contest_submission as app

class PolicyTests(unittest.TestCase):
 def setUp(self):
  self.data={'x':np.arange(12,dtype=float).reshape(4,3),'y':np.array([0,1,0,1]),'ids':['a','b','c','d']}
  self.stage=p.projection(self.data,self.data)
  self.plans={'clean_polish':{'learning_rate':.001},'gain_robust':{'learning_rate':.002}}
 def assess(self,history,**kw):
  return p.assessment('A',kw.get('parent','parent'),kw.get('stage',self.stage),kw.get('plans',self.plans),history,kw.get('seconds',600))
 def records(self):
  return [dict(round=i,family=f,parent_sha256='parent',projection=self.stage,plan_sha256=p.plan_digest(plan),training={'epochs':16,'search_complete':True}) for i,(f,plan) in enumerate(self.plans.items(),1)]
 def test_digest_ignores_identity_order_but_detects_content(self):
  other={k:v[::-1] if k in ('x','y') else ['other']*4 for k,v in self.data.items()}
  self.assertEqual(p.split_digest(other),p.split_digest(self.data))
  other['y']=other['y'].copy();other['y'][0]=7
  self.assertNotEqual(p.split_digest(other),p.split_digest(self.data))
  other=copy.deepcopy(self.data);other['x'][0,0]+=.1
  self.assertNotEqual(p.split_digest(other),p.split_digest(self.data))
 def test_premature_retain_requires_probe(self):
  state=self.assess([]);family,reason=p.choose('retain_parent',state,600)
  self.assertIn(family,self.plans);self.assertEqual(reason,'premature_retain_replaced_by_probe')
 def test_repeated_retains_do_not_count_as_experiments(self):
  state=self.assess([{'training':None,'round':i,'family':'retain_parent','projection':self.stage} for i in range(4,11)])
  self.assertEqual(state['consecutive_skipped_rounds'],7);self.assertFalse(state['retain_allowed'])
 def test_measured_exhaustion_allows_retention(self):
  state=self.assess(self.records());self.assertTrue(state['retain_allowed'])
  self.assertEqual(p.choose('clean_polish',state,600)[0],'retain_parent')
 def test_new_parent_data_or_plan_reopens_search(self):
  records=self.records()
  self.assertTrue(self.assess(records,parent='new')['eligible_routes'])
  for field in ['train_sha256','validation_sha256']:
   changed=dict(self.stage,**{field:'new'})
   state=self.assess(records,stage=changed)
   self.assertTrue(state['projection_changed']);self.assertEqual(len(state['eligible_routes']),2)
  plans=copy.deepcopy(self.plans);plans['clean_polish']['learning_rate']=.003
  self.assertEqual(self.assess(records,plans=plans)['eligible_routes'],['clean_polish'])
 def test_partial_training_does_not_exhaust_route(self):
  records=self.records();records[0]['training']['search_complete']=False
  self.assertEqual(self.assess(records)['eligible_routes'],['clean_polish'])
 def test_budget_exhaustion_before_and_after_model(self):
  self.assertTrue(self.assess([],seconds=1)['retain_allowed'])
  self.assertEqual(p.choose('clean_polish',self.assess([]),1),('retain_parent','insufficient_training_time'))
 def test_schema_nan_rejected(self):
  data=copy.deepcopy(self.data);data['x'][0,0]=float('nan')
  with self.assertRaises(ValueError):p.split_digest(data)
 def test_global_regression_gain_cannot_hide_short_life_harm(self):
  y=np.array([0,0,1000,1000,1000,1000.])
  before=np.array([2,2,1100,1100,1100,1100.]);after=np.array([20,20,1050,1050,1050,1050.])
  self.assertLess(np.mean((after-y)**2),np.mean((before-y)**2))
  self.assertLess(np.mean(abs(after-y)),np.mean(abs(before-y)))
  self.assertFalse(p.ranges_preserved(p.regression_ranges(after,y),p.regression_ranges(before,y)))
  self.assertTrue(p.ranges_preserved(p.regression_ranges(y,y),p.regression_ranges(before,y)))
 def test_life_range_boundaries_and_missing_ranges(self):
  y=np.array([0,30,31,240,241.]);ranges=p.regression_ranges(y,y)
  self.assertEqual([r['samples'] for r in ranges],[2,2,1])
  self.assertFalse(p.ranges_preserved(ranges[:-1],ranges))
 def test_policy_change_invalidates_old_experiment(self):
  records=self.records()
  with patch.object(p,'VERSION','next-policy-version'):
   self.assertEqual(len(self.assess(records)['eligible_routes']),2)
 def test_first_stage_keeps_structural_route_reachable(self):
  root=Path(os.environ.get('PTR_WORKSPACE',Path(__file__).resolve().parents[2]));model=app.backend('A').load(root/'cpu-a-guide-20261110-v1/checkpoint.npz')
  plans=app.plans_for('A',model,{'y':np.array([0]*20+[1]*2+[2,3,4,5])})
  self.assertEqual(set(plans),{'capacity64'});self.assertEqual(plans['capacity64']['hidden'],64)
 def test_epoch_guard_uses_parent_not_previous_candidate(self):
  root=Path(os.environ.get('PTR_WORKSPACE',Path(__file__).resolve().parents[2]));model=app.backend('A').load(root/'cpu-a-guide-20261110-v1/checkpoint.npz')
  data={'x':np.zeros((8,128)),'y':np.arange(8)%6,'groups':np.arange(8).astype(str)}
  plan=dict(app.plans_for('A',model)['capacity64'],max_epochs=2)
  before={'macro_f1':.70,'accuracy':.80};first={'macro_f1':.75,'accuracy':.81};second={'macro_f1':.72,'accuracy':.85}
  with tempfile.TemporaryDirectory() as folder,patch.object(app,'measure',side_effect=[before,first,second,second]):
   result=app.execute('A',model,data,data,plan,Path(folder),60)
  self.assertEqual(result['best_epoch'],2);self.assertEqual(result['selected'],second)
  self.assertFalse(app.improves('A',second,first));self.assertTrue(app.improves('A',second,before))

if __name__=='__main__':unittest.main(verbosity=2)
