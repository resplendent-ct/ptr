import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[n]='1'
import sys,json,shutil
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'output/c_baseline_floor_v75_20261130';SRC=Path('/tmp/c75-source');shutil.copytree(ROOT/'artifacts/contest-abc-c-baseline-floor-v75',SRC,ignore=shutil.ignore_patterns('__pycache__','_c_fast_native.so'));(SRC/'_c_fast_native.so').symlink_to('/app/_c_fast_native.so');sys.path[:0]=[str(SRC),str(SRC/'official-sdk')]
import contest_submission as app
import source_score_expert as expert
from source_support_guard import reference
from condition_calibration import labels
from c_rmse_consistency import active
from stage_recovery import route_indices
r=json.loads((ROOT/'output/worst_repair_v74_20261130/sdk-worst-repair-v74-C-rmse/report.json').read_text());model=app.backend('C').load(ROOT/r['rounds'][-1]['checkpoint']);from c_rmse_consistency import initialize_baseline_floor
initialize_baseline_floor(model)
original=app.backend('C').load(ROOT/'cpu-c-guide-20261110-v1/checkpoint.npz');data={s:app.rows_data([json.loads(l) for l in (ROOT/'cpu-c-guide-20261110-v1/public'/f'{s}.jsonl').read_text().splitlines()],model) for s in ('train','validation')};y=data['validation']['y'];geom=model.meta['source_support_guard']['condition'];vi=geom['sensor_indices'];mean=np.asarray(geom['sensor_mean']);constant=np.asarray(model.meta['source_baseline_recovery']['constant_mask'],bool);rows=[]
configs=[dict(name='smooth',scale=.01,power=4,floor=.1),dict(name='zero_weak',scale=.01),dict(name='reference_on_uncertain')]
specs=[('clean',0,0.)]+[(kind,seed,mag) for seed in (755101,755107) for mag in (.003,.006,.01,.02,.03,.08,.3) for kind in ('gain','offset','noise','sparse','student','drop')]
for kind,seed,mag in specs:
 x=expert.perturb('C',data['validation']['x'],data['train']['x'],model,seed,mag,kind);p=model.predict(x);raw=reference(model,x,bounded=False);np.testing.assert_allclose(raw,original.predict(x),rtol=1e-12,atol=1e-9);lab=labels(x,geom);mask=constant[lab]&(abs(mean[lab])>1e-6);rel=np.abs(x[:,vi]-mean[lab])/np.maximum(abs(mean[lab]),1.);e=np.sqrt(np.sum(rel**2*mask,axis=1)/np.maximum(mask.sum(1),1));use=active(model,x)&(route_indices(model,x)<0)
 def rmse(q):return float(np.sqrt(np.mean((q-y)**2)))
 base=rmse(raw);row=dict(kind=kind,seed=seed,magnitude=mag,baseline=base,parent=rmse(p),candidates={})
 for c in configs:
  if c['name']=='smooth':alpha=c['floor']+(1-c['floor'])*np.minimum(1.,(e/c['scale'])**c['power'])
  elif c['name']=='zero_weak':alpha=(e>=c['scale']).astype(float)
  else:alpha=0.
  q=np.where(use,raw+alpha*(p-raw),p);row['candidates'][c['name']]=rmse(q)
 rows.append(row);(OUT/'integrated-confirmation.json').write_text(json.dumps(dict(configs=configs,cases=rows),indent=2)+'\n');print(kind,seed,mag,'base',base,'old',row['parent'],'new',row['candidates'],flush=True)
summary={name:dict(min_improvement=min(row['baseline']-row['candidates'][name] for row in rows),violations=sum(row['candidates'][name]>row['baseline']+1e-8 for row in rows),mean=float(np.mean([row['candidates'][name] for row in rows])),worst=max(row['candidates'][name] for row in rows)) for name in [c['name'] for c in configs]}
(OUT/'integrated-confirmation.json').write_text(json.dumps(dict(configs=configs,summary=summary,cases=rows),indent=2)+'\n');print(summary,flush=True)
