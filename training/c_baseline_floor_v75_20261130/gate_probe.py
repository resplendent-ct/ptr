import sys,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];SRC=ROOT/'artifacts/contest-abc-worst-repair-v74';sys.path[:0]=[str(SRC),str(SRC/'official-sdk')]
import contest_submission as app
import source_score_expert as expert
from condition_calibration import labels
r=json.loads((ROOT/'output/continuation_repair_v73_20261130/sdk-continuation-repair-v73-C-qualified/report.json').read_text());model=app.backend('C').load(ROOT/r['rounds'][-1]['checkpoint'])
data={s:app.rows_data([json.loads(l) for l in (ROOT/'cpu-c-guide-20261110-v1/public'/f'{s}.jsonl').read_text().splitlines()],model) for s in ('train','validation')};y=data['validation']['y'];geom=model.meta['source_support_guard']['condition'];vi=geom['sensor_indices'];mean=np.asarray(geom['sensor_mean']);constant=np.asarray(model.meta['source_baseline_recovery']['constant_mask'],bool)
source=ROOT/'output/worst_repair_v74_20261130';cases=json.loads((source/'C-positive-guard.json').read_text())['cases'];arrays=[]
for i,c in enumerate(cases):
 d=np.load(source/'frozen-case-cache'/f'{i}.npz');p=d['p'];raw=d['raw'];use=d['use'];x=expert.perturb('C',data['validation']['x'],data['train']['x'],model,c['seed'],c['magnitude'],c['kind']);lab=labels(x,geom);mask=constant[lab]&(abs(mean[lab])>1e-6);rel=np.abs(x[:,vi]-mean[lab])/np.maximum(abs(mean[lab]),1.);energy=np.sqrt(np.sum(rel**2*mask,axis=1)/np.maximum(mask.sum(1),1));arrays.append((p,raw,use,energy))
configs=[dict(scale=s,power=p,floor=f) for s in (.005,.01,.015,.02,.03,.05) for p in (1,2,4) for f in (0.,.1,.2)]
results=[]
for cfg in configs:
 values=[];gains=[]
 for c,(p,raw,use,e) in zip(cases,arrays):
  alpha=cfg['floor']+(1-cfg['floor'])*np.minimum(1.,(e/cfg['scale'])**cfg['power']);q=np.where(use,raw+alpha*(p-raw),p);rmse=float(np.sqrt(np.mean((q-y)**2)));base=float(np.sqrt(np.mean((raw-y)**2)));values.append(dict(rmse=rmse,baseline=base,gain=base-rmse));gains.append((base-rmse)/max(base-46.0175908,1e-6))
 results.append(dict(config=cfg,min_improvement=min(v['gain'] for v in values),min_gain=min(gains),mean=float(np.mean([v['rmse'] for v in values])),worst=max(v['rmse'] for v in values),cases=values))
results.sort(key=lambda r:r['min_gain'],reverse=True)
(ROOT/'output/c_baseline_floor_v75_20261130/gate-probe.json').write_text(json.dumps(results,indent=2)+'\n')
for r in results[:12]:print({k:v for k,v in r.items() if k!='cases'})
