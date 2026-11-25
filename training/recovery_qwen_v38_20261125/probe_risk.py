"""Training-only risk evidence; validation is used only to compare fixed options."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import sys,json,copy
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'output/recovery_qwen_v38_20261125'
sys.path.insert(0,str(ROOT/'training/score_aligned_v37_20261125'))
from common import dataset,transform,app
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
m,t,v=dataset('B');y=v['y'];p=m.predict(v['x'])
def metrics(q,mask=None):
 z=np.ones(len(y),dtype=bool) if mask is None else mask;e=(q-y)[z];s=(q-y)[z&(y<=30)]
 return dict(n=int(z.sum()),mae=float(abs(e).mean()),rmse=float(np.sqrt((e*e).mean())),short_mae=float(abs(s).mean()) if len(s) else None,short_rmse=float(np.sqrt((s*s).mean())) if len(s) else None)
features=lambda x:np.sign(x)*np.log1p(abs(x))
sc=StandardScaler().fit(features(t['x']));tx=sc.transform(features(t['x']));vx=sc.transform(features(v['x']))
classifiers={}
for threshold in (30.,120.):
 target=t['y']<=threshold
 if min(target.sum(),(~target).sum())<20:continue
 for kind in ('logistic','qda'):
  clf=LogisticRegression(C=.1,class_weight='balanced',max_iter=1000) if kind=='logistic' else QuadraticDiscriminantAnalysis(reg_param=.1)
  clf.fit(tx,target);classifiers[f'{kind}-{int(threshold)}']=clf.predict_proba(vx)[:,1]
rows=[];cases=[]
for seed,mag in ((1701,.2),(2903,.3)):
 g,b=transform('B',t,seed,mag,m);raw=m.predict(v['x']*g+b);baseline=metrics(raw)
 case=dict(seed=seed,raw=baseline,calibrated=metrics(p),bands=[])
 for lo,hi in ((0,30),(30,120),(120,500),(500,100000)):
  mask=(y>=lo)&(y<hi);case['bands'].append(dict(lo=lo,hi=hi,raw=metrics(raw,mask),calibrated=metrics(p,mask)))
 for name,prob in classifiers.items():
  for confidence in (.5,.8,.95):
   for rawmax in (30.,120.):
    q=np.where((prob>=confidence)&(raw<=rawmax),raw,p);score=metrics(q)
    allowed=score['short_mae']<=baseline['short_mae']*1.03+1e-9 and score['short_rmse']<=baseline['short_rmse']*1.03+1e-9 and score['rmse']<=baseline['rmse']
    rows.append(dict(seed=seed,classifier=name,confidence=confidence,rawmax=rawmax,metrics=score,allowed=allowed))
 cases.append(case);print('CASE',json.dumps(case),flush=True)
 print('BEST',seed,json.dumps(sorted([r for r in rows if r['seed']==seed and r['allowed']],key=lambda r:r['metrics']['mae'])[:5]),flush=True)
(OUT/'risk-probe.json').write_text(json.dumps(dict(cases=cases,candidates=rows),indent=2))
