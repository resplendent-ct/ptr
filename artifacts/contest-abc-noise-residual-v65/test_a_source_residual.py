import copy,json,tempfile,unittest
from pathlib import Path
import numpy as np
import contest_submission as app
import a_source_residual as head
from a_margin_guard import effective_count

class SourceResidualTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.root=Path(__file__).resolve().parents[2];cls.parent=app.backend('A').load(cls.root/'outputs/efficiency-v33-20261124/selected-A/checkpoint.npz')
  with (cls.root/'cpu-a-guide-20261110-v1/public/train.jsonl').open() as f:d=app.rows_data((json.loads(line) for line in f),cls.parent)
  cls.x=np.r_[d['x'],d['x']*1.01];cls.y=np.tile(d['y'],2)
 def fixture(self):
  m=copy.deepcopy(self.parent);head.initialize(m,self.x,self.y);return m
 def test_initial_function_and_optimizer_preserved(self):
  m=self.fixture();q=self.x[::17];np.testing.assert_array_equal(m.predict(q),self.parent.predict(q))
  for group in ('params','first','second'):
   for k,v in getattr(self.parent,group).items():np.testing.assert_array_equal(v,getattr(m,group)[k])
 def test_source_update_risk_evidence_and_fixed_projection(self):
  m=self.fixture();projection=m.params['ars_projection'].copy();head.advance(m,self.x,self.y);m.validate();self.assertEqual(m.meta['a_source_residual']['steps'],1);self.assertGreater(np.max(abs(m.params['ars_coef'])),0);np.testing.assert_array_equal(m.params['ars_projection'],projection)
  for k,v in self.parent.params.items():np.testing.assert_array_equal(v,m.params[k])
  base=m._predict_without_source_residual(self.x);candidate=head.ungated_candidate(m,self.x,base);code=head.gate_indices(m,self.x,base,candidate);a=base.argmax(1);b=candidate.argmax(1);wins=np.bincount(code,weights=(b==self.y)&(a!=self.y),minlength=432);losses=np.bincount(code,weights=(a==self.y)&(b!=self.y),minlength=432);use=m.params['ars_allowed']>0;self.assertTrue(np.all((wins+losses)[use]>=8));self.assertTrue(np.all((wins-losses)[use]>=2*np.sqrt((wins+losses)[use])))
 def test_checkpoint_independent_queries_and_negative_guard(self):
  m=self.fixture();head.advance(m,self.x,self.y);m.meta['a_source_residual']['steps']=8;m.params['ars_allowed'][:]=1;q=self.x[::19].copy();q[::3,1]=-1;expected=m.predict(q);np.testing.assert_allclose(expected.sum(1),1,atol=1e-12);np.testing.assert_allclose(expected,np.r_[tuple(m.predict(x[None]) for x in q)],rtol=1e-12,atol=1e-12);np.testing.assert_array_equal(expected[::3],m._predict_without_source_residual(q)[::3])
  with tempfile.TemporaryDirectory() as folder:
   p=Path(folder)/'checkpoint.npz';m.save(p);loaded=app.backend('A').load(p);np.testing.assert_array_equal(loaded.predict(q),expected)
 def test_existing_frozen_reference_accepts_zero_effect_new_head(self):
  parent=app.backend('A').load(self.root/'output/robust_methods_v54_20261128/sdk-candidate/2/candidate/checkpoint.npz');m=copy.deepcopy(parent);q=self.x[::23];expected=parent.predict(q);head.initialize(m,self.x,self.y);m.validate();np.testing.assert_array_equal(m.predict(q),expected);self.assertLess(effective_count(m),100000)
 def test_source_support_bound_and_pointwise_fallback(self):
  m=self.fixture();head.advance(m,self.x,self.y);expected=max(1e-12,float(np.quantile(head.support_distance(m,self.x),.9)));self.assertAlmostEqual(m.params['ars_support_limit'][0],expected)
  m.meta['a_source_residual']['steps']=8;m.params['ars_allowed'][:]=1;m.params['ars_coef'][0,0]=100
  q=self.x[::11].copy();outside=head.support_distance(m,q)>expected;self.assertTrue(outside.any());base=m._predict_without_source_residual(q);np.testing.assert_array_equal(m.predict(q)[outside],base[outside])
 def test_late_activation_and_dictionary_budget(self):
  d=dict(x=self.x,y=self.y);early=app.plans_for('A',copy.deepcopy(self.parent),d);self.assertFalse(any(p.get('source_residual') for p in early.values()))
  mature=app.backend('A').load(self.root/'output/robust_methods_v54_20261128/sdk-candidate/2/candidate/checkpoint.npz');plans=app.plans_for('A',mature,d);self.assertTrue(plans['margin_source_recovery']['source_residual']);extra=sum(int(np.prod(v)) for v in head.SHAPES.values());self.assertLessEqual(effective_count(mature)+extra+12*plans['margin_source_recovery']['margin_dictionary_new'],100000)
 def test_invalid_schema_and_gate_rejected(self):
  for field in ('gate','counts','variance','support','state'):
   m=self.fixture()
   if field=='gate':m.params['ars_allowed'][0]=.5
   elif field=='counts':m.meta['a_source_residual']['class_counts'][0]+=1
   elif field=='variance':m.params['ars_variance'][0,0]=0
   elif field=='support':m.params['ars_support_limit'][0]=-1
   else:m.meta['a_source_residual']=[]
   with self.assertRaises(ValueError):m.validate()

if __name__=='__main__':unittest.main()
