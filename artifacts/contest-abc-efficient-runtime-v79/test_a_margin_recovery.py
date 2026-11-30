"""Eligibility and migration contract for continued gas margin adaptation."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import contest_submission as app
import continuation_policy as cp

class MarginRecoveryTests(unittest.TestCase):
    def model(self,bank=True):
        return SimpleNamespace(meta=dict(hidden=64,gas_margin_heads={'version':1},
            source_gas_pairs={'steps':2,'ramp_epochs':8} if bank else None))
    def plans(self,model,training):
        with patch.object(app,'_plans_for',return_value={'hold_clean':dict(max_epochs=18)}):
            return app.plans_for('A',model,training)
    def test_prerequisites_and_class_support(self):
        data=dict(y=np.arange(600)%6)
        self.assertNotIn('margin_source_recovery',self.plans(self.model(False),data))
        self.assertNotIn('margin_source_recovery',self.plans(self.model(),None))
        self.assertNotIn('margin_source_recovery',self.plans(self.model(),dict(y=np.arange(510)%6)))
        self.assertNotIn('margin_source_recovery',self.plans(self.model(),dict(y=np.zeros(600))))
        self.assertIn('margin_source_recovery',self.plans(self.model(),data))
    def test_bounded_zero_coefficient_growth_and_ramps(self):
        plan=self.plans(self.model(),dict(y=np.arange(600)%6))['margin_source_recovery']
        self.assertTrue(plan['hold_inherited_ramps'])
        self.assertTrue(plan['pair_preserve_strength'])
        self.assertTrue(plan['extend_margin_dictionary'])
        self.assertEqual((plan['max_epochs'],plan['margin_dictionary_new'],plan['margin_dictionary_maximum']),(8,128,1024))
        self.assertEqual(plan['selection_primary'],'macro_f1')
        self.assertFalse(plan['fixed_endpoint'])
    def test_route_is_measured_once_per_parent_and_projection(self):
        plans=self.plans(self.model(),dict(y=np.arange(600)%6));data={'train_sha256':'x'}
        result=cp.assessment('A','parent',data,plans,[],60)
        self.assertEqual(result['eligible_routes'][0],'margin_source_recovery')
        history=[dict(family='margin_source_recovery',parent_sha256='parent',projection=data,
            plan_sha256=result['plan_sha256']['margin_source_recovery'],round=1,
            training=dict(epochs=8,search_complete=True))]
        self.assertNotIn('margin_source_recovery',cp.assessment('A','parent',data,plans,history,60)['eligible_routes'])
        self.assertIn('margin_source_recovery',cp.assessment('A','new-parent',data,plans,history,60)['eligible_routes'])

if __name__=='__main__':unittest.main()
