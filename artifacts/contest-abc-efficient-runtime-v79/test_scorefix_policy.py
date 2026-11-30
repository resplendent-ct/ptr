"""Failure cases from the formal report, plus resource/candidate invariants."""
import copy,json,unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import adaptive_policy as a
import continuation_policy as p
from recovery_policy import trials
import numeric_runtime as n
from test_numeric_runtime import reference

class ScoreFixTests(unittest.TestCase):
 def setUp(self):
  rng=np.random.default_rng(3);self.data=dict(x=rng.normal(size=(400,3)),y=np.arange(400,dtype=float))
  self.metrics=dict(rmse=40.,mae=30.,nasa_score=10000.)
  self.diagnosis=a.diagnose('C',self.data,self.data,self.metrics,[])
  self.plan={'probe':{'learning_rate':.001}}
  self.stage=p.projection(self.data,self.data)
 def record(self,*,parent='same',data=None,diagnosis=None):
  return dict(round=2,family='probe',parent_sha256=parent,projection=data or self.stage,
   diagnosis=diagnosis or self.diagnosis,plan_sha256=p.plan_digest(self.plan['probe']),
   training=dict(parent=self.metrics,selected=self.metrics,epochs=6,best_epoch=0,search_complete=True,total_seconds=20.))
 def enrich(self,history,data,diagnosis,parent='same'):
  return a.enrich('C',p.assessment('C',parent,data,self.plan,history,600),history,diagnosis,SimpleNamespace(meta={'source_compensation':{'steps':8}}))
 def test_failed_probes_transfer_only_to_similar_public_projection(self):
  records=[self.record(),self.record()]
  small=dict(x=self.data['x']+.001,y=self.data['y']);stage=p.projection(small,small)
  diagnosis=a.diagnose('C',small,small,self.metrics,[])
  self.assertNotEqual(stage,self.stage)
  policy=self.enrich(records,stage,diagnosis)
  self.assertEqual(policy['eligible_routes'],[]);self.assertEqual(policy['deferred_similar_failures'],['probe'])
  self.assertTrue(policy['retain_allowed'])
  big=dict(x=self.data['x']+2.,y=self.data['y']);stage2=p.projection(big,big)
  diagnosis2=a.diagnose('C',big,big,self.metrics,[])
  self.assertEqual(self.enrich(records,stage2,diagnosis2)['eligible_routes'],['probe'])
  self.assertEqual(self.enrich(records,stage,diagnosis,parent='different')['eligible_routes'],['probe'])
 def test_rmse_increase_reopens_a_similar_failed_route(self):
  record=self.record();record['parent_validation']=self.metrics
  small=dict(x=self.data['x']+.001,y=self.data['y']);stage=p.projection(small,small)
  diagnostic=a.diagnose('C',small,small,dict(self.metrics,rmse=45.,nasa_score=20000.),[record])
  self.assertTrue(diagnostic['response_risk_increased'])
  self.assertEqual(self.enrich([record,record],stage,diagnostic)['eligible_routes'],['probe'])
 def test_no_inference_of_similar_data_from_absent_diagnostics(self):
  record=self.record();record.pop('diagnosis');other=dict(self.stage,train_sha256='new')
  self.assertEqual(self.enrich([record,record],other,self.diagnosis)['eligible_routes'],['probe'])
 def test_change_uses_selected_baseline_instead_of_old_parent_metric(self):
  history=[dict(parent_validation={'accuracy':.8,'macro_f1':.7},training={'selected':{'accuracy':.95,'macro_f1':.93}})]
  d=a.diagnose('A',self.data,self.data,{'accuracy':.95,'macro_f1':.93},history)
  self.assertEqual(d['validation_metric_change'],0.)
 def test_course_history_accounts_for_each_substep(self):
  row=self.record();other=dict(row,family='other')
  hist=[dict(family='outer',experiments=[row,other])]
  self.assertEqual(trials(hist),[row,other])
  self.assertEqual(p.assessment('C','same',self.stage,self.plan,hist,600)['eligible_routes'],[])
 def test_b_prerequisites_follow_success_not_round_number(self):
  plans={k:{} for k in ('log_physics','physical_residual','clean_polish','quantile_trees')}
  history=[dict(round=9,family='outer',experiments=[dict(family='physical_residual',training={'epochs':2,'best_epoch':2})])]
  policy=p.assessment('B','parent',self.stage,plans,history,600)
  self.assertEqual(policy['eligible_routes'][0],'log_physics')
 def test_compact_request_preserves_tiny_learning_rate_and_only_offered_routes(self):
  plans={'tiny':{'learning_rate':1e-9,'max_epochs':8,'followup_if_improved':'next'},'exhausted':{'learning_rate':1.}}
  context=dict(dataset='C',plans=plans,continuation_policy=dict(eligible_routes=['tiny'],diagnosis=self.diagnosis),previous_experiments=[])
  q=a.compact_context(context)
  self.assertEqual(list(q['plans']),['tiny']);self.assertEqual(q['plans']['tiny']['learning_rate'],1e-9)
  self.assertEqual(q['plans']['tiny']['followup_if_improved'],'next')
  self.assertNotIn('projection_signature',json.dumps(q))
 def test_packed_router_handles_live_values_threshold_boundaries_and_cache_eviction(self):
  rng=np.random.default_rng(7)
  for count in (1,2,3,7,16):
   state=dict(roots=[3*i for i in range(count)],nodes=[],intercept=.125)
   for i in range(count):state['nodes'] += [[i%3,3*i+1,3*i+2,.1*i],[0,-1,-1,0.],[0,-1,-1,0.]]
   values=rng.normal(size=count*3);x=rng.normal(size=(8,3));x[0]=0.
   for ordered in (False,True):
    np.testing.assert_array_equal(n.predict_forest(x,state,values,ordered=ordered),reference(x,state,values,ordered))
    values[-1]+=100
    np.testing.assert_array_equal(n.predict_forest(x,state,values,ordered=ordered),reference(x,state,values,ordered))
   n.clear()
   np.testing.assert_array_equal(n.predict_forest(x[::-1],state,values,ordered=True),reference(x[::-1],state,values,True))

if __name__=='__main__':unittest.main()
