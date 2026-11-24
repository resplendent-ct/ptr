import unittest
from types import SimpleNamespace
import numpy as np
import adaptive_policy as p
import continuation_policy as base

class AdaptiveTests(unittest.TestCase):
 def setUp(self):
  self.data={'x':np.arange(24,dtype=float).reshape(8,3),'y':np.arange(8,dtype=float)}
  self.projection=base.projection(self.data,self.data)
  self.plans={'a':{'max_epochs':10},'b':{'max_epochs':10}}
  self.model=SimpleNamespace(meta={'source_compensation':{}})
 def record(self,family='a',gain=0,complete=False):
  return dict(family=family,round=1,parent_sha256='parent',projection=self.projection,
    plan_sha256=base.plan_digest(self.plans[family]),training=dict(epochs=3,search_complete=complete,
    parent={'rmse':50},selected={'rmse':50-gain},seconds=30,best_epoch=int(gain>0)))
 def assess(self,records,parent='parent'):
  a=base.assessment('C',parent,self.projection,self.plans,records,600)
  return p.enrich('C',a,records,{},self.model)
 def test_failure_changes_priority_and_budget(self):
  a=self.assess([self.record()]);self.assertEqual(a['eligible_routes'],['b','a'])
  self.assertEqual(a['route_seconds']['a'],90);self.assertEqual(a['route_seconds']['b'],120)
 def test_partial_retries_are_bounded_but_new_parent_reopens(self):
  records=[self.record(),self.record()]
  self.assertEqual(self.assess(records)['eligible_routes'],['b'])
  self.assertIn('a',self.assess(records,parent='different')['eligible_routes'])
 def test_measured_improvement_changes_ranking(self):
  a=self.assess([self.record('b',gain=5)])
  self.assertEqual(a['eligible_routes'][0],'b')
  self.assertGreater(a['route_evidence']['b']['gain_per_second'],0)
 def test_shift_diagnosis_uses_features_not_ids(self):
  shifted=dict(self.data,x=self.data['x']+10000)
  d=p.diagnose('C',self.data,shifted,{'rmse':30},[])
  self.assertEqual(d['diagnosis'],'feature_shift')
  self.assertEqual(p.diagnose('C',self.data,self.data,{'rmse':30},[])['diagnosis'],'stable_features')
 def test_context_drops_receipts_and_raw_history(self):
  c=p.compact_context({'dataset':'C','round':1,'parent_validation':{},'rule':'test',
    'plans':self.plans,'previous_experiments':[{'round':1,'model_reply':'secret-like irrelevant payload'}],
    'host_history':[{'nested':'x'*20000}]})
  self.assertNotIn('host_history',c);self.assertNotIn('model_reply',str(c))

if __name__=='__main__':unittest.main()
