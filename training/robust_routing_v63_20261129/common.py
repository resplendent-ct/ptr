import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[name]='1'
import sys,json,copy,time,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];SRC=ROOT/'artifacts/contest-abc-robust-routing-v63';OUT=ROOT/'output/robust_routing_v63_20261129'
sys.path[:0]=[str(SRC),str(SRC/'official-sdk')]
import contest_submission as app
import source_score_expert as expert
PACK={'B':'cpu-b-rul-20261110-v1','C':'cpu-c-guide-20261110-v1'}

def load(key):
 old=ROOT/'output/tail_guard_v60_20261128';r=json.loads((old/f'sdk-tail-guard-v60-{key}-linux-release/report.json').read_text());m=app.backend(key).load(ROOT/r['rounds'][1]['checkpoint'])
 if key=='B':
  r=json.loads((old/'sdk-bc-rmse-v58-B-linux-independent/report.json').read_text());v58=app.backend(key).load(ROOT/r['rounds'][1]['checkpoint'])
 else:v58=copy.deepcopy(m);v58.meta['source_score_expert']['amount']=0.
 baseline=app.backend(key).load(ROOT/PACK[key]/'checkpoint.npz')
 data={s:app.rows_data((json.loads(l) for l in (ROOT/PACK[key]/'public'/f'{s}.jsonl').read_text().splitlines()),m) for s in ('train','validation')}
 return m,v58,baseline,data

def metrics(y,p):
 e=p-y;return dict(rmse=float(np.sqrt(np.mean(e*e))),mae=float(np.mean(abs(e))))

def specs(seeds=(610101,610107)):
 return [(0,0.,'clean')]+[(s,m,k) for s in seeds for m in (.01,.08,.3,.9) for k in ('gain','offset','noise','sparse','student','drop')]

def summarize(cases):
 out={}
 for name in ('v58','parent','candidate'):
  gains=[(c['baseline']['rmse']-c[name]['rmse'])/(c['baseline']['rmse']-c['reference']['rmse']) for c in cases if c['baseline']['rmse']-c['reference']['rmse']>1e-6];mean=float(np.mean(gains));worst=min(gains)
  out[name]=dict(mean_gain=mean,worst_gain=worst,points=5*np.clip(mean,0,1)+5/3*np.clip(worst,0,1),mean_rmse=float(np.mean([c[name]['rmse'] for c in cases])),worst_rmse=max(c[name]['rmse'] for c in cases))
 out['score_delta']=out['candidate']['points']-out['parent']['points'];out['shortlife_vs_v58']=max(c['shortlife']['candidate']['rmse']/max(c['shortlife']['v58']['rmse'],1e-9)-1 for c in cases);out['shortlife_vs_parent']=max(c['shortlife']['candidate']['rmse']/max(c['shortlife']['parent']['rmse'],1e-9)-1 for c in cases);out['regressions']=sum(c['candidate']['rmse']>c['parent']['rmse']+1e-8 for c in cases)
 return out
