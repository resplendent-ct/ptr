import copy
import tempfile
import unittest
from pathlib import Path
import numpy as np
import contest_submission as app
import source_gas_pairs as gas
import source_spectral_mix as spectral
from trial_a.model import Model as GasModel
from harness_b_router_v17.model import Model as BearingModel
from harness_b_router_v17.worker import fit_epoch


class SourcePrototypeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng=np.random.default_rng(123)
        cls.ax=np.exp(rng.normal(size=(144,128)));cls.ay=np.arange(144)%6
        cls.a=GasModel('classification',[str(i) for i in range(128)],['Ethanol','Ethylene','Ammonia','Acetaldehyde','Acetone','Toluene'],cls.ax,cls.ay,hidden=8)
        cls.a.fit(cls.ax,cls.ay,1);cls.ag=copy.deepcopy(cls.a);gas.initialize(cls.ag,cls.ax,cls.ay,{})
        cls.bx=np.exp(rng.normal(size=(640,34)));cls.by=500+20*cls.bx[:,2]
        cls.b=BearingModel('regression',[str(i) for i in range(34)],[],cls.bx,cls.by,hidden=8)
        cls.b.fit(cls.bx,cls.by,1);cls.bs=copy.deepcopy(cls.b);spectral.initialize(cls.bs,cls.bx,cls.by,dict(seed=42))

    def test_zero_effect_preserves_parent_and_optimizer(self):
        for old,new,x in [(self.a,self.ag,self.ax),(self.b,self.bs,self.bx)]:
            np.testing.assert_array_equal(old.predict(x),new.predict(x))
            for group in ('params','first','second'):
                for key,value in getattr(old,group).items():np.testing.assert_array_equal(value,getattr(new,group)[key])
            np.testing.assert_array_equal(old.mean,new.mean);np.testing.assert_array_equal(old.scale,new.scale)
            self.assertLess(new.meta['parameter_count'],100000)

    def test_save_reload_single_row_and_order_invariance(self):
        for original,x,advance,loader in [(self.ag,self.ax,gas.advance,GasModel),(self.bs,self.bx,spectral.advance,BearingModel)]:
            model=copy.deepcopy(original)
            for _ in range(8):advance(model)
            with tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)/'model.npz';model.save(path);restored=loader.load(path)
                expected=model.predict(x[:12]);np.testing.assert_array_equal(expected,restored.predict(x[:12]))
                np.testing.assert_allclose(expected,np.concatenate([restored.predict(row[None]) for row in x[:12]],axis=0),rtol=1e-11,atol=1e-10)
                np.testing.assert_allclose(expected,restored.predict(x[:12][::-1])[::-1],rtol=1e-11,atol=1e-10)

    def test_spectral_derivative_and_real_backbone_update(self):
        state=dict(self.bs.meta['source_spectral_mix'],steps=8)
        base=np.array([10.,120.,300.,800.,1000.]);kernel=np.array([30.,80.,290.,830.,1100.]);energy=np.array([2.,300.,200.,1100.,900.]);eps=1e-5
        _,derivative=spectral.mixture(base,kernel,energy,state)
        fd=(spectral.mixture(base+eps,kernel,energy,state)[0]-spectral.mixture(base-eps,kernel,energy,state)[0])/(2*eps)
        np.testing.assert_allclose(fd,derivative,atol=2e-8)
        model=copy.deepcopy(self.bs);plan=app.plans_for('B',model)['clean_polish'];plan.update(noise=0.,dropout=0.,learning_rate=1e-8)
        fit_epoch(model,dict(x=self.bx,y=self.by,groups=None,group_membership_known=False),plan)
        self.assertFalse(np.array_equal(model.params['w1'],self.bs.params['w1']))
        self.assertGreater(model.meta['steps'],self.bs.meta['steps'])

    def test_malformed_state_rejected(self):
        for original,key,field,value in [(self.ag,'source_gas_pairs','steps',-1),(self.ag,'source_gas_pairs','ss',[0.]*112),(self.bs,'source_spectral_mix','bandwidth',float('nan')),(self.bs,'source_spectral_mix','ramp_epochs',0)]:
            model=copy.deepcopy(original);model.meta[key][field]=value
            with self.assertRaises(ValueError):model.validate()


if __name__=='__main__':unittest.main()
