import copy,tempfile,unittest
from pathlib import Path
import numpy as np
import source_life_risk as risk
from harness_b_router_v17.model import Model

class RiskTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  rng=np.random.default_rng(29);cls.x=np.exp(rng.normal(size=(640,34)));cls.y=np.maximum(0,600+550*np.log(cls.x[:,0])+30*rng.normal(size=640))
  cls.base=Model('regression',[str(i) for i in range(34)],[],cls.x,cls.y,hidden=8);cls.base.fit(cls.x,cls.y,1)
  cls.model=copy.deepcopy(cls.base);risk.initialize(cls.model,cls.x,cls.y,dict(seed=42))
 def test_zero_effect_migration_preserves_optimizer(self):
  np.testing.assert_array_equal(self.base.predict(self.x),self.model.predict(self.x))
  for group in ('params','first','second'):
   for k,v in getattr(self.base,group).items():np.testing.assert_array_equal(v,getattr(self.model,group)[k])
 def test_portable_reload_and_query_independence(self):
  model=copy.deepcopy(self.model);model.meta['source_life_risk']['steps']=7
  with tempfile.TemporaryDirectory() as tmp:
   path=Path(tmp)/'risk.npz';model.save(path);loaded=Model.load(path)
   np.testing.assert_array_equal(model.predict(self.x),loaded.predict(self.x))
   batch=loaded.predict(self.x[:8]);single=np.array([loaded.predict(x[None])[0] for x in self.x[:8]])
   np.testing.assert_allclose(batch,single,rtol=1e-10,atol=1e-10)
   np.testing.assert_allclose(batch,loaded.predict(self.x[:8][::-1])[::-1],rtol=1e-10,atol=1e-10)
 def test_live_weights_not_cached(self):
  model=copy.deepcopy(self.model);before=risk.heads(model,self.x[:8]);model.params['risk_linear'][0]+=.25;model.params['risk_kernel'][0]+=.2;after=risk.heads(model,self.x[:8])
  self.assertGreater(np.max(abs(before[0]-after[0])),1e-6);self.assertGreater(np.max(abs(before[2]-after[2])),1e-6)
 def test_derivative_matches_finite_difference(self):
  s=dict(self.model.meta['source_life_risk'],steps=7)
  base=np.array([20.,250.,600.,800.,1200.]);a=np.array([.99,.95,.85,.91,.99]);b=np.array([.9,.83,.2,.99,.98]);r=np.ones(5)*5.;eps=1e-5
  _,actual=risk.mixture(base,a,b,r,s)
  expected=(risk.mixture(base+eps,a,b,r,s)[0]-risk.mixture(base-eps,a,b,r,s)[0])/(2*eps)
  np.testing.assert_allclose(actual,expected,rtol=1e-7,atol=1e-7)
 def test_corrupt_probability_and_bounds_fail(self):
  model=copy.deepcopy(self.model);model.params['risk_qscales'][0,0]=0
  with self.assertRaises(ValueError):model.validate()
  model=copy.deepcopy(self.model);model.meta['source_life_risk']['kernel_strength']=1.
  with self.assertRaises(ValueError):model.validate()
 def test_insufficient_source_classes_fail(self):
  model=copy.deepcopy(self.base)
  with self.assertRaises(ValueError):risk.initialize(model,self.x,np.zeros(len(self.x)),{})

if __name__=='__main__':unittest.main()
