import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import sys,json,time,copy,re,hashlib
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[2];S=Path(os.environ.get('VALIDATION_SOURCE',str(R/'artifacts/contest-abc-posterior-v67')));O=R/'output/score_tradeoff_v70_20261129';sys.path[:0]=[str(S),str(S/'official-sdk')]
import contest_submission as app,source_score_expert as expert,stage_recovery as sr
from condition_calibration import labels

def load(key):
 folder=R/('output/rule_recovery_v64_20261129/sdk-rule-recovery-v64-B-linux-speed'if key=='B'else 'output/posterior_refinement_v67_20261129/sdk-posterior-v67-C-linux-release');run=json.loads((folder/'report.json').read_text());m=app.backend(key).load(R/run['rounds'][-1]['checkpoint'])
 def read(stage,split):
  rows=[json.loads(l)for l in (folder/stage/f'{split}.jsonl').open()];data=app.rows_data(rows,m);data['group']=np.array([re.sub(r'_(?:s|c)\d+$','',r['id'])for r in rows]);return data
 return m,read,folder

def metric(y,p):
 e=p-y;short=y<=30;return dict(rmse=float(np.sqrt(np.mean(e*e))),mae=float(np.mean(abs(e))),short_rmse=float(np.sqrt(np.mean(e[short]**2)))if short.any()else 0.,short_mae=float(np.mean(abs(e[short])))if short.any()else 0.,short_rows=int(short.sum()),rows=len(y))

def slice_data(ds,ix):return {k:v[ix]for k,v in ds.items()if isinstance(v,np.ndarray)and len(v)==len(ds['y'])}

def group_folds(ds,key):
 gs=np.unique(ds['group'])
 if key=='B':return [np.flatnonzero(ds['group']==g)for g in gs]
 # Whole engines grouped; split stratified by public dataset prefix, IDs for evaluation only.
 groups=[[],[]]
 for prefix in sorted(set(g[:5]for g in gs)):
  part=gs[np.array([g.startswith(prefix)for g in gs])];part=np.random.default_rng(690101).permutation(part)
  for j,g in enumerate(part):groups[j%2].append(g)
 return [np.flatnonzero(np.isin(ds['group'],part))for part in groups]

def aggregate(cases):
 return dict(parent_mean=float(np.mean([c['parent']['rmse']for c in cases])),candidate_mean=float(np.mean([c['candidate']['rmse']for c in cases])),parent_worst=max(c['parent']['rmse']for c in cases),candidate_worst=max(c['candidate']['rmse']for c in cases),regressions=sum(c['candidate']['rmse']>c['parent']['rmse']+1e-8 for c in cases),largest_regression=max(c['candidate']['rmse']-c['parent']['rmse']for c in cases),short_max_relative=max(c['candidate']['short_rmse']/max(c['parent']['short_rmse'],1e-8)-1 for c in cases))

def fit_affine(source,current,key,m):
 scale=np.maximum(source.std(0),1e-6);a=np.quantile(source,(.1,.25,.5,.75,.9),axis=0);b=np.quantile(current,(.1,.25,.5,.75,.9),axis=0);span=np.maximum(a[4]-a[0],scale*.01);gain=np.clip((b[4]-b[0])/span,.5,2.);offset=b[2]-gain*a[2];active=source.std(0)>scale*.01
 if key=='C':allowed=np.zeros(source.shape[1],bool);allowed[m.meta['source_support_guard']['condition']['sensor_indices']]=True;active &= allowed
 return dict(gain=np.where(active,gain,1.),offset=np.where(active,offset,0.))

def restored(x,entry):return (x-entry['offset'])/entry['gain']
