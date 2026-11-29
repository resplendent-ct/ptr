import copy,json,tempfile,unittest
from pathlib import Path
import numpy as np
import contest_submission as app
import stage_recovery as sr
ROOT=Path(__file__).resolve().parents[2]
class PostGuardTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  f=ROOT/'output/supported_adaptation_v62_20261129/sdk-supported-adaptation-v62-B-linux-final';r=json.loads((f/'report.json').read_text());cls.old=app.backend('B').load(ROOT/r['rounds'][-1]['checkpoint']);cls.new=copy.deepcopy(cls.old);cls.new.meta['source_denoising']['version']=4;cls.new.validate();cls.data={s:app.rows_data([json.loads(l) for l in (f/s/'validation.jsonl').read_text().splitlines()],cls.old) for s in ('clean','other','noise')}
 def test_clean_and_inactive_are_preserved(self):
  for d in self.data.values():
   x=d['x'];mask=sr.route_indices(self.old,x)<0;np.testing.assert_allclose(self.new.predict(x[mask]),self.old.predict(x[mask]),rtol=1e-12,atol=1e-9)
 def test_short_life_errors_do_not_increase(self):
  for d in self.data.values():
   x=d['x'];short=d['y']<=30;a=self.old.predict(x);b=self.new.predict(x);self.assertTrue(np.all(abs(b[short]-d['y'][short])<=abs(a[short]-d['y'][short])+1e-9))
 def test_single_reload_and_validation_cache(self):
  from validation_workspace import NativeStore
  m=self.new;x=self.data['other']['x'][::50];p=m.predict(x);np.testing.assert_allclose([m.predict(q[None])[0] for q in x],p,rtol=1e-11,atol=1e-8);np.testing.assert_allclose(sr.predict(m,x,native=NativeStore({},'B').predict),p,rtol=1e-11,atol=1e-8)
  with tempfile.TemporaryDirectory() as d:
   cp=Path(d)/'checkpoint.npz';m.save(cp);np.testing.assert_array_equal(app.backend('B').load(cp).predict(x),p)
if __name__=='__main__':unittest.main()
