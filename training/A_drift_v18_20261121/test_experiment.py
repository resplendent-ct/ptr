import copy
import tempfile
import unittest
from pathlib import Path
import numpy as np
import experiment as e


class ContinuationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parent = e.app.backend('A').load(e.PARENT)
        cls.data = e.app.rows_data(e.rows('train'),cls.parent)
        cls.teacher = e.gas_pair.softmax(cls.parent.forward(cls.parent.normalized(cls.data['x']))[1])
        cls.experts = e.fusion.expert_evidence(cls.parent,cls.data['x'],cls.data['y'])

    def test_augmentation_preserves_layout_signs_and_input(self):
        x = self.data['x'].copy(); original = x.copy()
        np.testing.assert_array_equal(e.augment(x,1,0.,0.),x)
        a = e.augment(x,19,.15,.1)
        np.testing.assert_array_equal(a,e.augment(x,19,.15,.1))
        np.testing.assert_array_equal(x,original)
        np.testing.assert_array_equal(a[:,1::8],x[:,1::8])
        np.testing.assert_array_equal(np.sign(a),np.sign(x))
        self.assertFalse(np.array_equal(a,x))
        self.assertEqual(a.shape,x.shape)
        self.assertTrue(np.isfinite(a).all())

    def test_fused_anchor_gradient(self):
        model = copy.deepcopy(self.parent)
        x = self.data['x'][:16]; y = self.data['y'][:16]
        pair = e.gas_pair.scores(e.gas_pair.shape(x),model,exclude_matches=True)
        experts = {k:v[:16] for k,v in self.experts.items()}
        teacher = self.teacher[:16]
        def objective():return e.backbone_objective(model,x,y,pair,experts,teacher,1.)
        _, gradient = objective(); rng = np.random.default_rng(18)
        for name in ('w1','b1','w2','b2'):
            for flat in rng.choice(model.params[name].size,size=min(8,model.params[name].size),replace=False):
                index = np.unravel_index(flat,model.params[name].shape)
                old = model.params[name][index]; eps = 1e-6
                model.params[name][index] = old+eps; plus = objective()[0]
                model.params[name][index] = old-eps; minus = objective()[0]
                model.params[name][index] = old
                np.testing.assert_allclose(gradient[name][index],(plus-minus)/(2*eps),rtol=2e-3,atol=2e-6)

    def test_resume_preserves_optimizer_and_source_statistics(self):
        for arm in ('drift-backbone','drift-joint'):
            job = dict(seed=42,arm=arm,gain=.15,kinetics=.1)
            direct = copy.deepcopy(self.parent); direct.meta['learning_rate'] = 2e-5
            original_meta = copy.deepcopy(direct.meta)
            loss,_ = e.fit_epoch(direct,self.data,self.teacher,self.experts,job)
            self.assertTrue(np.isfinite(loss))
            self.assertEqual(direct.meta['steps']-self.parent.meta['steps'],7)
            self.assertEqual(direct.meta['epochs']-self.parent.meta['epochs'],1)
            self.assertTrue(any(not np.array_equal(direct.params[k],self.parent.params[k]) for k in ('w1','b1','w2','b2')))
            for k in ('mean','scale'):
                np.testing.assert_array_equal(getattr(direct,k),getattr(self.parent,k))
            for name,state in direct.meta['gas_experts'].items():
                for key in ('centers','mean','scale'):
                    self.assertEqual(state[key],original_meta['gas_experts'][name][key])
            with tempfile.TemporaryDirectory(prefix='ptr-a-drift-test-') as temp:
                p = Path(temp)/'checkpoint.npz'; direct.save(p)
                restored = e.app.backend('A').load(p)
                e.fit_epoch(direct,self.data,self.teacher,self.experts,job)
                e.fit_epoch(restored,self.data,self.teacher,self.experts,job)
                for group in ('params','first','second'):
                    for key in getattr(direct,group):
                        np.testing.assert_array_equal(getattr(direct,group)[key],getattr(restored,group)[key])
                self.assertEqual(direct.meta,restored.meta)
                x = self.data['x'][:32]
                np.testing.assert_array_equal(direct.predict(x),restored.predict(x))
                np.testing.assert_array_equal(restored.predict(x)[::-1],restored.predict(x[::-1]))


if __name__ == '__main__':unittest.main()
