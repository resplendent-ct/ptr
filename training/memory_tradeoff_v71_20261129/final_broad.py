import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import sys,json
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[2];O=R/'output/memory_tradeoff_v71_20261129';S=Path(os.environ.get('SDK_SOURCE',str(R/'artifacts/contest-abc-memory-tradeoff-v71')));sys.path[:0]=[str(S),str(S/'official-sdk')]
import contest_submission as app,source_score_expert as expert
folders={v:O/f'sdk-{v}-C-linux-release' for v in ('posterior-v67','memory-tradeoff-v71')};models={}
for v,f in folders.items():
 run=json.loads((f/'report.json').read_text());assert len(run['rounds'])==10;models[v]=app.backend('C').load(R/run['rounds'][-1]['checkpoint'])
parent,candidate=models.values();f=folders['memory-tradeoff-v71'];data={s:app.rows_data((json.loads(l) for l in (f/'clean'/f'{s}.jsonl').read_text().splitlines()),candidate) for s in ('train','validation')};x0=data['validation']['x'];y=data['validation']['y'];short=y<=30

def metric(p):
 e=p-y;return dict(rmse=float(np.sqrt(np.mean(e*e))),mae=float(np.mean(abs(e))),short_rmse=float(np.sqrt(np.mean(e[short]**2))),short_mae=float(np.mean(abs(e[short]))))
records=[]
for kind,seed,mag in [('clean',0,0.)]+[(k,s,a) for s in (712301,712307) for a in (.01,.03,.08,.3) for k in ('gain','offset','noise','sparse','student','drop')]+[('gain',648301,.01),('gain',648307,.01)]:
 x=expert.perturb('C',x0,data['train']['x'],candidate,seed,mag,kind);p=parent.predict(x);q=candidate.predict(x);records.append(dict(kind=kind,seed=seed,magnitude=mag,parent=metric(p),candidate=metric(q)));print(kind,seed,mag,records[-1]['parent']['rmse'],records[-1]['candidate']['rmse'],flush=True)
summary=dict(rows=len(y),cases=len(records),parent_mean=float(np.mean([r['parent']['rmse'] for r in records])),candidate_mean=float(np.mean([r['candidate']['rmse'] for r in records])),parent_worst=max(r['parent']['rmse'] for r in records),candidate_worst=max(r['candidate']['rmse'] for r in records),regressions=sum(r['candidate']['rmse']>r['parent']['rmse']+1e-8 for r in records),largest_regression=max(r['candidate']['rmse']-r['parent']['rmse'] for r in records),short_max_relative=max(r['candidate']['short_rmse']/r['parent']['short_rmse']-1 for r in records),effective_parameters=expert.parameter_footprint(candidate,candidate.meta['input_alignment']))
(O/'final-broad.json').write_text(json.dumps(dict(scope='Actual Linux source and native library; frozen end-of-ten-round checkpoints; full existing public validation cohort and fresh synthetic distortions, not hidden data.',summary=summary,cases=records),indent=2));print(summary,flush=True)
