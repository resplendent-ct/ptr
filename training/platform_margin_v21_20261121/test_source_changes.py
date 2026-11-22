import unittest,copy
from replay import *
import numpy as np
import gas_margin_heads as margin,gas_support_guard as guard
class SourceChangeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m=app.backend('A').load(ROOT/json.loads((OUT/'replay-A.json').read_text())['selected_checkpoint'])
        cls.d=app.rows_data([json.loads(x) for x in (ROOT/'cpu-a-guide-20261110-v1/public/train.jsonl').read_text().splitlines()],cls.m)
    def test_reordered_source_update_is_identical(self):
        a=copy.deepcopy(self.m);b=copy.deepcopy(self.m);x=self.d['x'];y=self.d['y'];order=np.random.default_rng(17).permutation(len(y))
        margin.fit_epoch(a,x,y);margin.fit_epoch(b,x[order],y[order])
        for k in margin.NAMES:np.testing.assert_array_equal(a.params[k],b.params[k])
        np.testing.assert_allclose(guard.source_support(a,x)[order],guard.source_support(a,x[order]),rtol=0,atol=1e-12)
    def test_changed_projection_and_absent_class(self):
        m=copy.deepcopy(self.m);mask=self.d['y']!=5;x=self.d['x'][mask][:96];y=self.d['y'][mask][:96]
        # Ensure a real heterogeneous source-only subset while class 5 stays absent.
        ids=np.concatenate([np.flatnonzero(self.d['y']==c)[:12] for c in range(5)]);x=self.d['x'][ids];y=self.d['y'][ids]
        old={k:m.params[k].copy() for k in margin.NAMES};state=copy.deepcopy(m.meta['gas_margin_heads']['heads']);loss,proof=margin.fit_epoch(m,x,y);m.validate()
        self.assertTrue(np.isfinite(loss));self.assertEqual(state,m.meta['gas_margin_heads']['heads'])
        for name in ['static','dynamic']:
            np.testing.assert_array_equal(old[f'margin_{name}_coef'][:,5],m.params[f'margin_{name}_coef'][:,5]);self.assertEqual(old[f'margin_{name}_bias'][5],m.params[f'margin_{name}_bias'][5])
        self.assertEqual(guard.source_support(m,x).shape,(len(x),));p=m.predict(x);self.assertTrue(np.isfinite(p).all());np.testing.assert_allclose(p.sum(1),1,atol=1e-14)
    def test_large_initial_source_is_bounded(self):
        m=app.backend('A').load(ROOT/'output/A_generalization_v19_20261121/jobs/balanced-seed42/last.npz');x=np.tile(self.d['x'],(2,1));y=np.tile(self.d['y'],2);before=m.predict(x[:8])
        margin.initialize(m,x,y,dict(weights=[.25,.5,.25],cutoff_factor=.8,width=0.,ramp_epochs=4));m.validate()
        self.assertLessEqual(len(m.meta['gas_margin_heads']['heads']['static']['centers']),512);np.testing.assert_array_equal(before,m.predict(x[:8]))
if __name__=='__main__':unittest.main()
