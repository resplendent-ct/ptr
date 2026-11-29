import copy,tempfile,unittest
from pathlib import Path
import numpy as np
import source_energy_correction as energy
from harness_b_router_v17.model import Model

class EnergyTests(unittest.TestCase):
 def setUp(self):
  rng=np.random.default_rng(42);self.x=np.exp(rng.normal(size=(256,34)));self.y=np.maximum(0,750-50*np.log(self.x[:,2])+20*np.log(self.x[:,19])**2)
  self.m=Model('regression',[str(i) for i in range(34)],[],self.x,self.y,hidden=8);self.m.fit(self.x,self.y,2)
 def test_zero_migration_true_source_fit_and_reload(self):
  before=copy.deepcopy(self.m);energy.initialize(self.m,self.x,self.y,dict(cutoff=500,alpha=10))
  np.testing.assert_array_equal(before.predict(self.x),self.m.predict(self.x))
  for group in ('params','first','second'):
   for k,v in getattr(before,group).items():np.testing.assert_array_equal(v,getattr(self.m,group)[k])
  energy.fit_epoch(self.m,self.x,self.y);self.assertGreater(np.linalg.norm(self.m.params[energy.NAME]),0.)
  with tempfile.TemporaryDirectory() as tmp:
   path=Path(tmp)/'m.npz';self.m.save(path);loaded=Model.load(path)
   np.testing.assert_array_equal(self.m.predict(self.x),loaded.predict(self.x));energy.fit_epoch(self.m,self.x,self.y);energy.fit_epoch(loaded,self.x,self.y)
   np.testing.assert_array_equal(self.m.params[energy.NAME],loaded.params[energy.NAME])
 def test_derivative_and_query_independence(self):
  energy.initialize(self.m,self.x,self.y,dict(cutoff=500));energy.fit_epoch(self.m,self.x,self.y);s=self.m.meta['source_energy_correction'];s['steps']=8
  base=np.array([20.,100.,800.,1200.]);head=np.array([5.,900.,1400.,700.]);eps=1e-5
  _,d=energy.mixture(base,head,s);fd=(energy.mixture(base+eps,head,s)[0]-energy.mixture(base-eps,head,s)[0])/(2*eps)
  np.testing.assert_allclose(d,fd,rtol=1e-7,atol=1e-7)
  a=self.m.predict(self.x);np.testing.assert_allclose(a,self.m.predict(self.x[::-1])[::-1],rtol=1e-12,atol=1e-12)
  np.testing.assert_allclose(a[:3],[self.m.predict(x[None])[0] for x in self.x[:3]],rtol=1e-12,atol=1e-12)
 def test_changed_source_and_corrupt_state(self):
  energy.initialize(self.m,self.x,self.y,dict(cutoff=500));a=copy.deepcopy(self.m);b=copy.deepcopy(self.m)
  energy.fit_epoch(a,self.x,self.y);energy.fit_epoch(b,self.x,self.y[::-1].copy());self.assertGreater(np.linalg.norm(a.params[energy.NAME]-b.params[energy.NAME]),.1)
  self.m.meta['source_energy_correction']['scale'][0]=0
  with self.assertRaises(ValueError):self.m.validate()

if __name__=='__main__':unittest.main()
