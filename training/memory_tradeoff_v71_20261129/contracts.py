"""Verify integrated memory against v69, serialization, fitting and packaging."""
import os,sys,json,copy,tempfile,time
from pathlib import Path
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
R=Path(__file__).resolve().parents[2];S=Path(os.environ.get('SDK_SOURCE',str(R/'artifacts/contest-abc-memory-tradeoff-v71')));O=R/'output/memory_tradeoff_v71_20261129';P=R/'output/promising_validation_v69_20261129';sys.path[:0]=[str(S),str(S/'official-sdk')]
import numpy as np
import contest_submission as app,stage_recovery as sr,source_score_expert as expert,c_calibration_memory as cm
folder=R/'output/posterior_refinement_v67_20261129/sdk-posterior-v67-C-linux-release';run=json.loads((folder/'report.json').read_text());m=app.backend('C').load(R/run['rounds'][-1]['checkpoint'])
def read(stage,split):return app.rows_data([json.loads(l)for l in (folder/stage/(split+'.jsonl')).open()],m)
source=read('clean','train');va=read('clean','validation');sig=json.loads((P/'C-source-signature.json').read_text());entries=json.loads((P/'C-fresh-stream-raw_only-8.json').read_text());candidate=copy.deepcopy(m);candidate.meta['input_alignment'][cm.KEY]=dict(version=1,source=sig,entries=entries);candidate.validate();count=expert.parameter_footprint(candidate,candidate.meta['input_alignment']);assert count<=99936
np.testing.assert_allclose(cm.signature(m,source)['quantiles'],sig['quantiles']);ref=sr.reference_model(m,m.meta['input_alignment']['identity_model'])
checks=[];timings={}
for name,kind,mag,seed in [('clean',None,0,0),('noise','noise',.08,710101),('gain','gain',.3,693107),('offset','offset',.3,693101),('unknown','gain',.08,710107)]:
 x=va['x'][::47][:256];x=x if kind is None else expert.perturb('C',x,source['x'],m,seed,mag,kind)
 route,_=cm.routes(m,x,entries);manual=m.predict(x)
 for j,e in enumerate(entries):
  use=route==j
  if use.any():manual[use]+=e['alpha']*(ref.predict(cm.restored(x[use],e))-manual[use])
 actual=candidate.predict(x);np.testing.assert_allclose(actual,manual,rtol=1e-10,atol=1e-8)
 single=np.array([candidate.predict(xx[None])[0]for xx in x]);np.testing.assert_allclose(actual,single,rtol=1e-9,atol=1e-7);np.testing.assert_allclose(actual,candidate.predict(x[::-1])[::-1],rtol=1e-9,atol=1e-7)
 with tempfile.TemporaryDirectory() as td:
  p=Path(td)/'checkpoint.npz';candidate.save(p);loaded=app.backend('C').load(p);np.testing.assert_allclose(actual,loaded.predict(x),rtol=1e-10,atol=1e-8)
 checks.append(dict(stage=name,manual_max_delta=float(np.max(abs(actual-manual))),single_max_delta=float(np.max(abs(actual-single)))))
 tt={n:[]for n in ('parent','memory')}
 for i in range(3):
  for n,f in ([('parent',m.predict),('memory',candidate.predict)] if i%2==0 else [('memory',candidate.predict),('parent',m.predict)]):
   t=time.perf_counter()
   for xx in x[:64]:f(xx[None])
   tt[n].append(1000*(time.perf_counter()-t)/min(64,len(x)))
 timings[name]={n:float(np.median(v))for n,v in tt.items()}
 print('contract',name,checks[-1],timings[name],flush=True)
# Source history contains only compact statistics. Re-fit the known shift using
# current source, select on current public validation, reload the exported model.
history=[dict(diagnosis=dict(projection_signature=dict(training={cm.KEY:sig})))];current=dict(source,x=expert.perturb('C',source['x'],source['x'],m,693101,.3,'offset'));valid=dict(va,x=expert.perturb('C',va['x'],source['x'],m,693101,.3,'offset'))
plans=cm.offer(m,{},current,history);assert 'conditional_memory' in plans
out=O/'direct-memory';out.mkdir(exist_ok=True);result=app.execute('C',m,current,valid,plans['conditional_memory'],out,60.);assert result['best_epoch']
saved=app.backend('C').load(out/'checkpoint.npz');assert saved.meta['steps']==m.meta['steps'];assert saved.meta['epochs']==m.meta['epochs']
for k in m.params:np.testing.assert_array_equal(saved.params[k],m.params[k]);np.testing.assert_array_equal(saved.first[k],m.first[k]);np.testing.assert_array_equal(saved.second[k],m.second[k])
for n in ('gain','offset'):np.testing.assert_allclose(cm.fit(m,current,sig)[n],plans['conditional_memory']['entry'][n])
# Invalid count and non-finite parameters fail checkpoint validation.
for broken in ('count','nan'):
 bad=copy.deepcopy(candidate)
 if broken=='count':bad.meta['input_alignment'][cm.KEY]['entries']*=2
 else:bad.meta['input_alignment'][cm.KEY]['entries'][0]['gain'][0]=float('nan')
 try:bad.validate()
 except ValueError:pass
 else:raise AssertionError('Invalid state accepted')
# Persisted memories stay available through a later legacy affine update.
plan=dict(app.plans_for('C',saved,current).get('clean_polish',{}));plan.update(max_epochs=1,min_epochs=1,patience=1,learning_rate=1e-9,residual_learning_rate=1e-9)
legacy=O/'direct-memory-legacy';legacy.mkdir(exist_ok=True);lr=app.execute('C',saved,current,valid,plan,legacy,30.)
if lr['best_epoch']:
 later=app.backend('C').load(legacy/'checkpoint.npz');assert cm.state_of(later)==cm.state_of(saved)
# Candidate bundles explicitly carry the new module.
bundle=O/'direct-memory-bundle';manifest=app.package_candidate('C',out/'checkpoint.npz',bundle);assert 'c_calibration_memory.py' in manifest['code_paths']
report=dict(passed=True,parameter_count=count,checks=checks,serving=timings,direct_fit=result,legacy_followup=lr,manifest=manifest)
(O/'memory-contracts-linux.json').write_text(json.dumps(report,indent=2));print('ALL MEMORY CONTRACTS PASSED',count,flush=True)
