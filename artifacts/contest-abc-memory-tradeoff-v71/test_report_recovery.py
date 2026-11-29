import copy
import unittest
from types import SimpleNamespace
import numpy as np
import continuation_policy as policy
import risk_kernel_refinement as refine
from recovery_policy import decorate

class ReportRecovery(unittest.TestCase):
    def test_c_prerequisite_first_and_fallback_after_completed_failure(self):
        plans={'clean_polish':{},'condition_capacity':{'structural_prerequisite':True}}
        first=policy.assessment('C','parent',{},plans,[],60.)
        self.assertEqual(first['eligible_routes'],['condition_capacity'])
        failed=dict(family='condition_capacity',parent_sha256='parent',projection={},
                    plan_sha256=first['plan_sha256']['condition_capacity'],
                    training=dict(epochs=8,best_epoch=0,search_complete=True))
        second=policy.assessment('C','parent',{},plans,[failed],60.)
        self.assertEqual(second['eligible_routes'],['clean_polish'])
        self.assertEqual(policy.choose('clean_polish',first,60.)[0],'condition_capacity')

    def test_b_refit_precedes_repeated_continuation(self):
        plans={'risk_kernel_refine':{},'risk_continue':{}}
        first=policy.assessment('B','parent',{},plans,[],60.)
        self.assertEqual(first['eligible_routes'],['risk_kernel_refine'])
        self.assertEqual(policy.choose('risk_continue',first,60.)[0],'risk_kernel_refine')
        drift=policy.assessment('B','parent',{},dict(plans,sensor_recalibration={}),[],60.)
        self.assertIn('sensor_recalibration',drift['eligible_routes'])

    def test_c_followup_does_not_change_selection_guards(self):
        original={'condition_capacity':{'hidden':128},'source_compensation':{'learning_rate':1e-9}}
        result=decorate('C',SimpleNamespace(meta={}),original)
        self.assertEqual(result['condition_capacity']['followup_if_improved'],'source_compensation')
        self.assertEqual(result['source_compensation'],original['source_compensation'])
        self.assertNotIn('followup_if_improved',original['condition_capacity'])

    def test_risk_head_success_offers_refit_in_same_bounded_course(self):
        from recovery_policy import next_route,course_limit
        plans=decorate('B',SimpleNamespace(meta={}),{'source_life_risk':{}})
        self.assertEqual(next_route('B','source_life_risk',plans,{'best_epoch':7},30,first_model=None),'risk_kernel_refine')
        self.assertIsNone(next_route('B','source_life_risk',plans,{'best_epoch':0},30,first_model=None))
        self.assertEqual(course_limit('B','log_physics'),8)

    def model(self):
        state=dict(steps=7,ramp_epochs=8,indices=[0,1],mean=[0.,0.],scale=[1.,1.],
                   bandwidth=2.,target_mean=0.,target_scale=1.,kernel_strength=.25)
        m=SimpleNamespace(meta={'source_life_risk':state},params={'risk_centers':np.array([[0.,0.],[1.,1.],[-1.,-1.]]),
                           'risk_kernel':np.zeros(3),'w1':np.ones((2,2))})
        m.predict=lambda x:np.full(len(x),2.)
        return m

    def test_source_refit_keeps_geometry_backbone_and_original_metadata(self):
        m=self.model();before=copy.deepcopy(m);rng=np.random.default_rng(9)
        x=np.exp(rng.normal(size=(512,2)));y=2+np.log(x[:,0])
        refine.fit_epoch(m,x,y,.25)
        self.assertGreater(np.linalg.norm(m.params['risk_kernel']),0.)
        np.testing.assert_array_equal(m.params['w1'],before.params['w1'])
        np.testing.assert_array_equal(m.params['risk_centers'],before.params['risk_centers'])
        self.assertEqual(m.meta,before.meta)
        # Reordering source rows does not change the learned predictor.
        n=self.model();refine.fit_epoch(n,x[::-1],y[::-1],.25)
        np.testing.assert_allclose(m.params['risk_kernel'],n.params['risk_kernel'],rtol=1e-8,atol=1e-8)
        with self.assertRaises(ValueError):refine.fit_epoch(m,x,y,0.)
        n.meta['input_alignment']={'active':True}
        with self.assertRaises(ValueError):refine.fit_epoch(n,x,y)
        n=self.model();n.meta['source_life_risk']['steps']=0
        with self.assertRaises(ValueError):refine.fit_epoch(n,x,y)

if __name__=='__main__':unittest.main()
