import copy,json,tempfile,unittest
from pathlib import Path
import numpy as np
import contest_submission as app
import source_denoising as denoise
ROOT=Path(__file__).resolve().parents[2]
class SourceDenoisingTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.model=app.backend('B').load(ROOT/'output/supported_adaptation_v62_20261129/direct-denoising-B/checkpoint.npz')
  folder=ROOT/'output/reference_floor_v61_20261129/sdk-tail-guard-v60-B-linux-development'
  cls.data={stage:app.rows_data([json.loads(l) for l in (folder/stage/'validation.jsonl').read_text().splitlines()][::30],cls.model) for stage in ('clean','noise')}
 def test_single_order_reload_immutable(self):
  m=self.model;x=self.data['noise']['x'];state=json.dumps(m.meta,sort_keys=True);p=m.predict(x)
  np.testing.assert_allclose([m.predict(q[None])[0] for q in x],p,rtol=1e-11,atol=1e-8);np.testing.assert_allclose(m.predict(x[::-1]),p[::-1],rtol=1e-11,atol=1e-8);self.assertEqual(state,json.dumps(m.meta,sort_keys=True))
  with tempfile.TemporaryDirectory() as d:
   f=Path(d)/'checkpoint.npz';m.save(f);q=app.backend('B').load(f);np.testing.assert_array_equal(q.predict(x),p)
 def test_clean_prediction_preserved(self):
  m=copy.deepcopy(self.model);x=self.data['clean']['x'];p=m.predict(x);m.meta['input_alignment'].pop('inactive_denoiser');np.testing.assert_array_equal(m.predict(x),p)
 def test_portable_and_cache(self):
  from validation_workspace import NativeStore
  import stage_recovery as sr
  m=self.model;x=self.data['noise']['x'];np.testing.assert_allclose(sr.predict(m,x,native=NativeStore({},'B').predict),m.predict(x),rtol=1e-11,atol=1e-8)
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'checkpoint.npz';m.save(p);folder=Path(d)/'candidate';app.package_candidate('B',p,folder);self.assertTrue((folder/'source_denoising.py').exists())
 def test_invalid_variance_and_noise(self):
  m=copy.deepcopy(self.model);m.meta['source_denoising']['variance'][0][0]=0
  with self.assertRaises(ValueError):m.validate()
  m=copy.deepcopy(self.model);denoise.state_of(m)['tau']=0
  with self.assertRaises(ValueError):m.validate()
 def test_new_route_reachable(self):
  import continuation_policy as policy
  plans={'risk_kernel_refine':dict(max_epochs=8),'source_gaussian_denoising':dict(max_epochs=32)}
  result=policy.assessment('B','parent',{'train_rows':1000,'validation_rows':1000},plans,[],600)
  self.assertEqual(result['eligible_routes'][0],'source_gaussian_denoising')
class PhysicalDenoisingTests(SourceDenoisingTests):
 @classmethod
 def setUpClass(cls):
  cls.model=app.backend('B').load(ROOT/'output/supported_adaptation_v62_20261129/direct-denoising-B-physics/checkpoint.npz')
  folder=ROOT/'output/supported_adaptation_v62_20261129/sdk-tail-guard-v60-B-linux-development'
  cls.data={stage:app.rows_data([json.loads(l) for l in (folder/stage/'validation.jsonl').read_text().splitlines()][::30],cls.model) for stage in ('clean','noise')}
 def test_reject_malformed_physics_gate(self):
  m=copy.deepcopy(self.model);denoise.state_of(m)['noise_gate']['upper']=-1
  with self.assertRaises(ValueError):m.validate()
 def test_short_reference_on_full_current_projection(self):
  import stage_recovery as sr
  folder=ROOT/'output/supported_adaptation_v62_20261129/sdk-tail-guard-v60-B-linux-development'
  d=app.rows_data([json.loads(l) for l in (folder/'noise/validation.jsonl').read_text().splitlines()],self.model);mask=d['y']<=30
  ref=sr.reference_without_expert(self.model,self.model.meta['input_alignment']);a=self.model.predict(d['x'])[mask]-d['y'][mask];b=ref._predict_native(d['x'])[mask]-d['y'][mask]
  self.assertLessEqual(np.mean(a*a),np.mean(b*b)+1e-7);self.assertLessEqual(np.mean(abs(a)),np.mean(abs(b))+1e-7)
class PhysicalRoutingTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.model=app.backend('B').load(ROOT/'output/supported_adaptation_v62_20261129/direct-B-physical-calibration/checkpoint.npz')
  cls.model.meta['source_denoising']['version']=3;cls.model.validate()
  folder=ROOT/'output/supported_adaptation_v62_20261129/sdk-tail-guard-v60-B-linux-development'
  cls.data={stage:app.rows_data([json.loads(l) for l in (folder/stage/'validation.jsonl').read_text().splitlines()],cls.model) for stage in ('clean','other','noise')}
 def test_physical_repair_routes_natural_outliers(self):
  import stage_recovery as sr
  from source_score_expert import physical_relations
  m=self.model;x=self.data['other']['x'];threshold=np.asarray(m.meta['source_score_expert']['geometry']['physics_threshold'])
  raw=np.max(abs(physical_relations(x))/threshold,axis=1);fixed=sr.apply_entry(x,m.meta['input_alignment']);valid=np.max(abs(physical_relations(fixed))/threshold,axis=1)<1.
  expected=(raw>1.)&valid;self.assertGreater(int(sum(expected)),1500);np.testing.assert_array_equal(sr.route_indices(m,x)[expected],np.zeros(sum(expected),dtype=int))
 def test_noise_cannot_select_incompatible_calibration(self):
  import stage_recovery as sr
  from source_score_expert import physical_relations
  m=self.model;x=self.data['noise']['x'];routes=sr.route_indices(m,x);threshold=np.asarray(m.meta['source_score_expert']['geometry']['physics_threshold'])
  for index,entry in enumerate([m.meta['input_alignment']]+m.meta['input_alignment'].get('memories',[])):
   use=routes==index
   if np.any(use):self.assertTrue(np.all(np.max(abs(physical_relations(sr.apply_entry(x[use],entry)))/threshold,axis=1)<1.))
  self.assertGreater(float(np.mean(routes<0)),.95)
 def test_noise_calibration_is_filtered_before_planning(self):
  m=self.model;noise=self.data['noise'];reference=m.meta['input_alignment']['reference'];gain=np.asarray(reference['scale'])/noise['x'].std(0);offset=np.asarray(reference['mean'])-gain*noise['x'].mean(0)
  plans={'sensor_recalibration':{'_input_alignment':dict(gain=gain.tolist(),offset=offset.tolist())}}
  result=denoise.offer('B',m,plans,noise);self.assertNotIn('sensor_recalibration',result);self.assertIn('source_gaussian_denoising',result)
 def test_coherent_calibration_remains_available(self):
  m=self.model;plan={'sensor_recalibration':{'_input_alignment':m.meta['input_alignment']}}
  result=denoise.offer('B',m,plan,self.data['other']);self.assertIn('sensor_recalibration',result)
 def test_order_and_reload_for_physical_route(self):
  m=self.model;x=self.data['other']['x'][::30];p=m.predict(x);np.testing.assert_allclose(m.predict(x[::-1]),p[::-1],rtol=1e-11,atol=1e-8);np.testing.assert_allclose([m.predict(q[None])[0] for q in x],p,rtol=1e-11,atol=1e-8)
  with tempfile.TemporaryDirectory() as d:
   cp=Path(d)/'checkpoint.npz';m.save(cp);np.testing.assert_array_equal(app.backend('B').load(cp).predict(x),p)
if __name__=='__main__':unittest.main()
