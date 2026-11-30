import copy,json,tempfile,unittest
from pathlib import Path
import numpy as np
import contest_submission as app,c_noise_prior as prior
from numeric_runtime import array
ROOT=Path(__file__).resolve().parents[2]
class PriorTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.model=app.backend('C').load(ROOT/'output/posterior_refinement_v67_20261129/direct-prior-adapter/checkpoint.npz')
  f=ROOT/'output/noise_residual_v65_20261129/sdk-noise-residual-v65-C-linux-release'
  cls.data={s:app.rows_data((json.loads(l) for l in (f/s/'validation.jsonl').read_text().splitlines()[::211]),cls.model)['x'] for s in ('clean','noise','shift','other')}
 def test_query_independence_and_reload(self):
  m=self.model;x=self.data['noise'];p=m.predict(x);before=json.dumps(m.meta,sort_keys=True)
  np.testing.assert_allclose([m.predict(q[None,:])[0] for q in x],p,rtol=1e-11,atol=1e-8);np.testing.assert_allclose(m.predict(x[::-1]),p[::-1],rtol=1e-11,atol=1e-8);self.assertEqual(before,json.dumps(m.meta,sort_keys=True))
  with tempfile.TemporaryDirectory() as d:
   f=Path(d)/'checkpoint.npz';m.save(f);n=app.backend('C').load(f);np.testing.assert_array_equal(n.predict(x),p)
   for k in m.params:np.testing.assert_array_equal(n.params[k],m.params[k]);np.testing.assert_array_equal(n.first[k],m.first[k]);np.testing.assert_array_equal(n.second[k],m.second[k])
 def test_clean_and_calibrated_queries_unchanged(self):
  m=copy.deepcopy(self.model);m.meta['input_alignment']['inactive_adapter']['amount']=0
  for stage in ('clean','shift','other'):np.testing.assert_array_equal(m.predict(self.data[stage]),self.model.predict(self.data[stage]))
 def test_packed_prior_equals_full_coordinates(self):
  from condition_calibration import labels as labels_of
  m=self.model;x=self.data['noise'][:48];tau=.03;s=m.meta['c_noise_prior'];c=m.meta['source_support_guard']['condition'];labels=labels_of(x,c);z=(x[:,c['sensor_indices']]-array(c['sensor_mean'])[labels])/array(s['scale']);expected=np.zeros_like(z);distance=np.zeros(len(x))
  for k,g in enumerate(s['groups']):
   ix=np.flatnonzero(labels==k)
   if not len(ix):continue
   active=g['active'];centers=np.zeros((16,21));centers[:,active]=array(g['centers']);cov=np.zeros((21,21));cov[np.ix_(active,active)]=array(g['covariance']);precision=np.linalg.inv(cov+tau*tau*np.eye(21));delta=z[ix,None,:]-centers[None];projected=delta@precision;dist=np.sum(delta*projected,2);lp=-.5*dist+np.log(array(g['weights']));lp-=lp.max(1)[:,None];w=np.exp(lp);w/=w.sum(1)[:,None];expected[ix]=z[ix]-tau*tau*np.sum(w[:,:,None]*projected,1);distance[ix]=dist.min(1)
  fixed,d=prior.restore(m,x,tau);np.testing.assert_allclose(fixed[:,c['sensor_indices']],expected*array(s['scale'])+array(c['sensor_mean'])[labels],rtol=1e-11,atol=1e-8);np.testing.assert_allclose(d,distance,rtol=1e-11,atol=1e-9)
 def test_invalid_prior_and_state_rejected(self):
  for field,value in [('tau',0),('support_limit',float('nan')),('support_quantile',1.),('amount',1.)]:
   m=copy.deepcopy(self.model);m.meta['input_alignment']['inactive_adapter'][field]=value
   with self.assertRaises(ValueError):m.validate()
  m=copy.deepcopy(self.model);m.meta['c_noise_prior']['groups'][0]['covariance'][0][0]=-1000
  with self.assertRaises(ValueError):m.validate()
  m=copy.deepcopy(self.model);m.meta['c_noise_prior']['groups'][0]['active'][0]=float(m.meta['c_noise_prior']['groups'][0]['active'][0])
  with self.assertRaises(ValueError):m.validate()
 def test_budget_and_portable_package(self):
  from source_score_expert import parameter_footprint
  m=self.model;self.assertLessEqual(parameter_footprint(m,m.meta['input_alignment']),99936)
  with tempfile.TemporaryDirectory() as d:
   f=Path(d);m.save(f/'checkpoint.npz');app.package_candidate('C',f/'checkpoint.npz',f/'candidate');self.assertTrue((f/'candidate/c_noise_prior.py').exists());self.assertTrue((f/'candidate/c_prior_adapter.py').exists())
if __name__=='__main__':unittest.main()
