"""Regression tests for a route that was available yet never reached in v56."""
import unittest
from types import SimpleNamespace
import numpy as np
import continuation_policy as policy
import adaptive_policy
from recovery_policy import decorate,course_limit


class ExecutionPathTests(unittest.TestCase):
    def test_source_bank_success_reaches_reference_then_residual(self):
        model=SimpleNamespace(meta={})
        plans=decorate('A',model,{'source_pairs_joint_early':{'source_gas_pairs':{'enabled':True}}})
        self.assertEqual(plans['source_pairs_joint_early']['followup_if_improved'],'margin_source_recovery')
        self.assertEqual(course_limit('A','source_pairs_joint_early'),3)
        model.meta.update(source_gas_pairs={},a_margin_guard={'version':1})
        plans=decorate('A',model,{'margin_source_recovery':{}})
        self.assertEqual(plans['margin_source_recovery']['followup_if_improved'],'source_residual_recovery')
        model.meta['a_source_residual']={'steps':1}
        self.assertNotIn('followup_if_improved',decorate('A',model,{'margin_source_recovery':{}})['margin_source_recovery'])

    def test_untried_prerequisite_survives_unrelated_failed_budget(self):
        d=dict(x=np.arange(24.).reshape(8,3),y=np.arange(8)%2)
        projection=policy.projection(d,d)
        plans={'hold_clean':{},'optional':{},'margin_source_recovery':{'structural_prerequisite':True}}
        history=[dict(round=i,family=f,parent_sha256='p',projection=projection,plan_sha256=policy.plan_digest(plans[f]),
            training=dict(epochs=8,search_complete=True,best_epoch=0,parent={'accuracy':.8},selected={'accuracy':.8},seconds=1))
            for i,f in enumerate(('hold_clean','optional'),1)]
        state=policy.assessment('A','p',projection,plans,history,600)
        state=adaptive_policy.enrich('A',state,history,{},SimpleNamespace(meta={}))
        self.assertEqual(state['eligible_routes'],['margin_source_recovery'])
        self.assertEqual(policy.choose('hold_clean',state,600)[0],'margin_source_recovery')
        # A genuinely completed failed prerequisite must not be forced forever.
        history.append(dict(history[0],family='margin_source_recovery',plan_sha256=policy.plan_digest(plans['margin_source_recovery'])))
        state=policy.assessment('A','p',projection,plans,history,600)
        self.assertEqual(state['eligible_routes'],[])

    def test_planner_receives_actual_residual_semantics(self):
        plans={'source_residual_recovery':dict(source_residual=True,structural_prerequisite=True,strategy='initialize_and_train')}
        context=adaptive_policy.compact_context(dict(dataset='A',plans=plans,
            continuation_policy=dict(eligible_routes=list(plans),required_prerequisites=list(plans))))
        self.assertTrue(context['plans']['source_residual_recovery']['source_residual'])
        self.assertIn('required_prerequisites',context['continuation_policy'])


if __name__=='__main__':unittest.main()
