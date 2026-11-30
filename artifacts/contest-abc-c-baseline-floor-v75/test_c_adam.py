import copy,importlib.util,unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import c_adam

class AdamTests(unittest.TestCase):
 def test_updates_match_numpy_bit_for_bit(self):
  rng=np.random.default_rng(4949);shapes=dict(w1=(51,128),b1=(128,),w2=(128,1),b2=(1,));m=SimpleNamespace(meta={},params={k:rng.normal(size=s) for k,s in shapes.items()},first={k:rng.normal(size=s) for k,s in shapes.items()},second={k:rng.random(s) for k,s in shapes.items()});reference=copy.deepcopy(m);adam=c_adam.Adam(m)
  if not adam.available:self.skipTest('Compiled arithmetic unavailable')
  for step in range(6631,6651):
   gradients={k:rng.normal(size=s) for k,s in shapes.items()};clip=.3;rate=.002
   self.assertTrue(adam.update(gradients,clip,rate,step))
   for k,g in gradients.items():
    g=g*clip;reference.first[k]=.9*reference.first[k]+.1*g;reference.second[k]=.999*reference.second[k]+.001*g*g
    reference.params[k]-=rate*(reference.first[k]/(1-.9**step))/(np.sqrt(reference.second[k]/(1-.999**step))+1e-8)
    for group in ('params','first','second'):np.testing.assert_array_equal(getattr(m,group)[k],getattr(reference,group)[k])
 def test_full_epochs_match_original_worker(self):
  path=Path(__file__).resolve().parent.parent/'contest-abc-c-speed-v48-exact/harness_c_v6/worker.py'
  if not path.exists():self.skipTest('Local cross-version reference unavailable')
  from test_source_robust_native import RobustNativeTests
  from harness_c_v6 import worker
  spec=importlib.util.spec_from_file_location('harness_c_v6.reference_worker',path);reference=importlib.util.module_from_spec(spec);spec.loader.exec_module(reference)
  RobustNativeTests.setUpClass();a=copy.deepcopy(RobustNativeTests.model);b=copy.deepcopy(a);plan=RobustNativeTests.plan;data=dict(x=RobustNativeTests.x,y=RobustNativeTests.y,groups=None,group_membership_known=False);ready_a=reference.prepare_training(a,data,plan);ready_b=worker.prepare_training(b,data,plan)
  for _ in range(9):
   expected=reference.fit_epoch(a,data,plan,prepared=ready_a);actual=worker.fit_epoch(b,data,plan,prepared=ready_b);self.assertEqual(actual,expected)
   for group in ('params','first','second'):
    for k,v in getattr(a,group).items():np.testing.assert_array_equal(v,getattr(b,group)[k])
   self.assertEqual(a.meta,b.meta)

if __name__=='__main__':unittest.main()
