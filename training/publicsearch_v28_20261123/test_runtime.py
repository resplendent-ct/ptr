import copy, tempfile, unittest
from pathlib import Path
import numpy as np
import run as study

class RuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root=Path(__file__).resolve().parents[4]
        cls.parent=study.app.backend('A').load(cls.root/study.PACKS['A']/'checkpoint.npz')
        cls.ds,_=study.data(cls.root,'A',cls.parent)

    def train(self,seed,selector=None):
        m=copy.deepcopy(self.parent)
        p=study.app.plans_for('A',m,self.ds['train'])['capacity64']
        p.update(max_epochs=2,training_seed=seed)
        test_root=self.root/'runs/harness/a-generalization-v28-tests';test_root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=test_root) as tmp:
            r=study.app.execute('A',m,self.ds['train'],self.ds['validation'],p,Path(tmp),30.,selector=selector)
        return m,r

    def test_real_seed_changes_training_but_repeat_is_exact(self):
        a,ra=self.train(42);b,rb=self.train(42);c,rc=self.train(43)
        self.assertTrue(all(np.array_equal(a.params[k],b.params[k]) for k in a.params))
        self.assertTrue(any(not np.array_equal(a.params[k],c.params[k]) for k in a.params))
        self.assertLessEqual(ra['migration_max_delta'],1e-8)
        self.assertTrue(ra['optimizer_preserved'])
        self.assertGreater(a.meta['steps'],self.parent.meta['steps'])

    def test_extra_guard_cannot_bypass_parent_retention(self):
        m,r=self.train(42,lambda m,v:dict(score=v['accuracy'],allowed=False))
        self.assertEqual(r['best_epoch'],0)
        self.assertEqual(r['selected'],r['parent'])

    def test_official_external_data_mapping_and_disjointness(self):
        ds,e=study.data(self.root,'A',self.parent,source=True)
        self.assertGreater(len(ds['train']['y']),2800)
        self.assertNotIn('batch10',set(ds['validation']['labels']))
        self.assertFalse(e['external']['batch10_used'])

    def test_tree_routes_reject_incompatible_pairing_before_training(self):
        m=copy.deepcopy(self.parent);m.meta['source_quantile_trees']={'version':1}
        self.assertFalse(study.compatible(m,{'mixup_alpha':.1}))
        self.assertTrue(study.compatible(m,{'balance_power':.5,'huber_delta':1.}))

    def test_declared_early_stop_floor_is_respected(self):
        m=copy.deepcopy(self.parent);p=study.app.plans_for('A',m,self.ds['train'])['capacity64']
        p.update(max_epochs=20,min_epochs=3,patience=3)
        test_root=self.root/'runs/harness/a-generalization-v28-tests';test_root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=test_root) as tmp:
            r=study.app.execute('A',m,self.ds['train'],self.ds['validation'],p,Path(tmp),30.,
                                selector=lambda m,v:dict(score=v['accuracy'],allowed=False))
        self.assertEqual(r['epochs'],3);self.assertEqual(r['best_epoch'],0)

if __name__=='__main__':unittest.main(verbosity=2)
