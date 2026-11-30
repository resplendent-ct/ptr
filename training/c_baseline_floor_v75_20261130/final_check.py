import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[n]='1'
import sys,json,shutil,tempfile
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'output/c_baseline_floor_v75_20261130';SRC=Path('/tmp/c75-source');shutil.copytree(ROOT/'artifacts/contest-abc-c-baseline-floor-v75',SRC,ignore=shutil.ignore_patterns('__pycache__','_c_fast_native.so'));(SRC/'_c_fast_native.so').symlink_to('/app/_c_fast_native.so');sys.path[:0]=[str(SRC),str(SRC/'official-sdk')]
import contest_submission as app
import source_score_expert as expert
from source_support_guard import reference
name=sys.argv[1] if len(sys.argv)>1 else 'main';folder=OUT/f'sdk-c-baseline-floor-v75-C-{name}';run=json.loads((folder/'report.json').read_text());assert len(run['rounds'])==10;model=app.backend('C').load(ROOT/run['rounds'][-1]['checkpoint']);original=app.backend('C').load(ROOT/'cpu-c-guide-20261110-v1/checkpoint.npz');data={s:app.rows_data([json.loads(l) for l in (folder/'clean'/f'{s}.jsonl').read_text().splitlines()],model) for s in ('train','validation')};y=data['validation']['y'];records=[];audit=[]
for r in run['rounds']:
 m=app.backend('C').load(ROOT/r['checkpoint']);m.validate();assert m.meta.get('c_baseline_floor');count=expert.parameter_footprint(m,m.meta.get('input_alignment',{}));assert count<=100000;assert (ROOT/r['checkpoint']).stat().st_size<=16*1024*1024
 for state in ([m.meta.get('input_alignment',{}).get('identity_model',{})]+[q.get('model',{}) for q in m.meta.get('input_alignment',{}).get('memories',[])]):
  if state:assert state['meta'].get('c_baseline_floor')
 audit.append(dict(round=r['round'],parameters=count))
specs=[('clean',0,0.)]+[(kind,seed,mag) for seed,magnitudes in [(737301,(.01,.03,.08,.3)),(737307,(.01,.03,.08,.3)),(755101,(.003,.006,.01,.02,.03,.08,.3)),(755107,(.003,.006,.01,.02,.03,.08,.3)),(755113,(.003,.006,.01,.02,.03,.08,.3))] for mag in magnitudes for kind in ('gain','offset','noise','sparse','student','drop')]
for kind,seed,mag in specs:
 x=expert.perturb('C',data['validation']['x'],data['train']['x'],model,seed,mag,kind);p=model.predict(x);raw=original.predict(x);np.testing.assert_allclose(raw,reference(model,x,bounded=False),rtol=1e-12,atol=1e-9)
 def rmse(q):return float(np.sqrt(np.mean((q-y)**2)))
 base=rmse(raw);value=rmse(p);record=dict(kind=kind,seed=seed,magnitude=mag,baseline_rmse=base,candidate_rmse=value,improvement=base-value);records.append(record)
 ids=np.linspace(0,len(y)-1,6,dtype=int);expected=p[ids];np.testing.assert_allclose(expected,model.predict(x[ids]),rtol=1e-10,atol=1e-8);np.testing.assert_allclose(expected,[model.predict(z[None])[0] for z in x[ids]],rtol=1e-10,atol=1e-8);np.testing.assert_allclose(expected[::-1],model.predict(x[ids][::-1]),rtol=1e-10,atol=1e-8)
 (OUT/f'final-{name}.json').write_text(json.dumps(dict(audit=audit,cases=records),indent=2)+'\n');print(kind,seed,mag,base,value,base-value,flush=True)
with tempfile.TemporaryDirectory() as td:
 path=Path(td)/'checkpoint.npz';model.save(path);loaded=app.backend('C').load(path);np.testing.assert_array_equal(model.predict(x[:12]),loaded.predict(x[:12]))
summary={}
for group,seeds in [('development',(0,737301,737307)),('confirmation',(755101,755107,755113)),('all',(0,737301,737307,755101,755107,755113))]:
 rows=[r for r in records if r['seed'] in seeds];summary[group]=dict(cases=len(rows),minimum_improvement=min(r['improvement'] for r in rows),baseline_violations=sum(r['improvement']< -1e-8 for r in rows),mean_rmse=float(np.mean([r['candidate_rmse'] for r in rows])),worst_rmse=max(r['candidate_rmse'] for r in rows))
(OUT/f'final-{name}.json').write_text(json.dumps(dict(summary=summary,audit=audit,cases=records,save_reload_single_order_parity=True),indent=2)+'\n');print(summary,flush=True)
