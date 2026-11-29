import copy,hashlib,json,tempfile,unittest
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import contest_submission as app
import a_source_distribution as head

class SourceDistributionTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  root=Path(__file__).resolve().parents[2];cls.parent=app.backend('A').load(root/'output/a_recovery_v52_20261128/sdk-candidate/2/candidate/checkpoint.npz')
  with (root/'cpu-a-guide-20261110-v1/public/train.jsonl').open() as f:d=app.rows_data((json.loads(line) for line in f),cls.parent)
  xs=[d['x']];ys=[d['y']]
  for b in range(3,10):
   with ZipFile(root/'data/raw/gas/source.zip') as f:lines=f.read(f'Dataset/batch{b}.dat').decode().splitlines()
   x=np.array([[float(v.split(':')[1]) for v in s.split()[1:]] for s in lines]);y=np.array([int(s.split()[0])-1 for s in lines]);q=x.astype('<f8').copy();q[q==0]=0;mask=np.array([int(hashlib.sha256(row.tobytes()).hexdigest()[:16],16)/2**64<.32 for row in q]);xs.append(x[mask]);ys.append(y[mask])
  cls.x=np.concatenate(xs);cls.y=np.concatenate(ys)
 def fixture(self):
  m=copy.deepcopy(self.parent);head.initialize(m,self.x,self.y);return m
 def test_zero_effect_and_inherited_state(self):
  m=self.fixture();q=self.x[::51];np.testing.assert_array_equal(m.predict(q),self.parent.predict(q))
  for group in ('params','first','second'):
   for k,v in getattr(self.parent,group).items():np.testing.assert_array_equal(v,getattr(m,group)[k])
 def test_update_checkpoint_and_geometry(self):
  m=self.fixture();projection=m.params['agd_projection'].copy();old=m.params['agd_means'].copy();q=self.x*1.01
  head.advance(m,q,self.y);m.validate();np.testing.assert_array_equal(projection,m.params['agd_projection']);self.assertGreater(np.max(abs(old-m.params['agd_means'])),0)
  for k,v in self.parent.params.items():np.testing.assert_array_equal(v,m.params[k])
  with tempfile.TemporaryDirectory() as folder:
   p=Path(folder)/'checkpoint.npz';m.save(p);loaded=app.backend('A').load(p);np.testing.assert_array_equal(m.predict(q[:64]),loaded.predict(q[:64]));self.assertLess(p.stat().st_size,16*1024*1024)
 def test_probability_and_pointwise_positive_guard(self):
  m=self.fixture();m.meta['a_source_distribution']['steps']=8;m.validate();q=self.x[::37].copy();q[::3,1]=-1.;p=m.predict(q);np.testing.assert_allclose(p.sum(1),1.,atol=1e-12);self.assertTrue(np.all(p>=0));np.testing.assert_allclose(p,np.concatenate([m.predict(row[None]) for row in q]),rtol=1e-12,atol=1e-12);np.testing.assert_array_equal(p[::3],self.parent.predict(q[::3]))
 def test_invalid_distribution_rejected(self):
  m=self.fixture();m.params['agd_precision']*=0
  with self.assertRaises(ValueError):m.validate()
  m=self.fixture();del m.params['agd_means']
  with self.assertRaises(ValueError):m.validate()

if __name__=='__main__':unittest.main()
