import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import json,sys,copy
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[2];O=R/'output/noise_residual_v65_20261129';S=R/'artifacts/contest-abc-noise-residual-v65';sys.path[:0]=[str(S),str(S/'official-sdk')]
import contest_submission as app
import source_score_expert as expert
f=R/'output/rule_recovery_v64_20261129/sdk-rule-recovery-v64-C-linux-speed';r=json.loads((f/'report.json').read_text());parent=app.backend('C').load(R/r['rounds'][-1]['checkpoint']);fit=app.backend('C').load(O/'direct-adapter-positive/checkpoint.npz');candidate=copy.deepcopy(parent);candidate.meta['input_alignment']['inactive_adapter']=copy.deepcopy(fit.meta['input_alignment']['inactive_adapter']);candidate.validate();data={s:app.rows_data((json.loads(l) for l in (f/'clean'/f'{s}.jsonl').read_text().splitlines()),parent) for s in ('train','validation')};x0=data['validation']['x'];y=data['validation']['y'];short=y<=30
metric=lambda p:{'rmse':float(np.sqrt(np.mean((p-y)**2))),'mae':float(np.mean(abs(p-y))),'short_rmse':float(np.sqrt(np.mean((p[short]-y[short])**2))),'short_mae':float(np.mean(abs(p[short]-y[short])))}
cases=[]
for seed,mag,kind in [(0,0.,'clean')]+[(s,m,k) for s in (649301,649307) for m in (.01,.03,.08,.3) for k in ('gain','offset','noise','sparse','student','drop')]:
 x=expert.perturb('C',x0,data['train']['x'],parent,seed,mag,kind);p=parent.predict(x);q=candidate.predict(x);cases.append(dict(seed=seed,magnitude=mag,kind=kind,parent=metric(p),candidate=metric(q)));print(kind,seed,mag,cases[-1]['parent']['rmse'],cases[-1]['candidate']['rmse'],flush=True)
summary=dict(cases=len(cases),rows_per_case=len(y),parent_mean=float(np.mean([r['parent']['rmse'] for r in cases])),candidate_mean=float(np.mean([r['candidate']['rmse'] for r in cases])),parent_worst=max(r['parent']['rmse'] for r in cases),candidate_worst=max(r['candidate']['rmse'] for r in cases),regressions=sum(r['candidate']['rmse']>r['parent']['rmse']+1e-8 for r in cases),largest_regression=max(r['candidate']['rmse']-r['parent']['rmse'] for r in cases),short_rmse_max_relative=max(r['candidate']['short_rmse']/r['parent']['short_rmse']-1 for r in cases),effective_parameters=expert.parameter_footprint(candidate,candidate.meta['input_alignment']))
(O/'positive-fresh-confirmation.json').write_text(json.dumps(dict(scope='Fresh corruptions, full existing public validation cohort, frozen residual and noise geometry, mature inherited model',summary=summary,cases=cases),indent=2));print(summary,flush=True)
