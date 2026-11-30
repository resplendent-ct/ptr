import copy,json,tempfile,unittest
from pathlib import Path
import numpy as np
import contest_submission as app
import stage_recovery as sr
ROOT=Path(__file__).resolve().parents[2]
class LowOutputTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  f=ROOT/'output/supported_adaptation_v62_20261129/sdk-supported-adaptation-v62-B-linux-final';r=json.loads((f/'report.json').read_text());cls.old=app.backend('B').load(ROOT/r['rounds'][-1]['checkpoint']);cls.new=copy.deepcopy(cls.old);cls.new.meta['source_denoising']['version']=4;cls.new.validate();cls.data={s:app.rows_data([json.loads(l) for l in (f/s/'validation.jsonl').read_text().splitlines()],cls.old) for s in ('clean','other','noise')}
 def test_applied_once_after_all_calibration_guards(self):
  for d in self.data.values():
   x=d['x'];p=self.old.predict(x);use=(sr.route_indices(self.old,x)>=0)&(p<=30);expected=np.where(use,np.clip(.8*p+5,0,30),p);np.testing.assert_array_equal(self.new.predict(x),expected)
 def test_mean_rmse_does_not_increase_on_matched_fixture(self):
  old=[];new=[]
  for d in self.data.values():
   old.append(np.mean((self.old.predict(d['x'])-d['y'])**2)**.5);new.append(np.mean((self.new.predict(d['x'])-d['y'])**2)**.5)
  self.assertLessEqual(np.mean(new),np.mean(old))
 def test_single_reload_and_validation_cache(self):
  from validation_workspace import NativeStore
  m=self.new;x=self.data['other']['x'][::50];p=m.predict(x);np.testing.assert_allclose([m.predict(q[None])[0] for q in x],p,rtol=1e-11,atol=1e-8);np.testing.assert_allclose(sr.predict(m,x,native=NativeStore({},'B').predict),p,rtol=1e-11,atol=1e-8)
  with tempfile.TemporaryDirectory() as d:
   cp=Path(d)/'checkpoint.npz';m.save(cp);np.testing.assert_array_equal(app.backend('B').load(cp).predict(x),p)
if __name__=='__main__':unittest.main()
