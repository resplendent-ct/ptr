import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import sys,json,copy,time
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[2];S=R/'artifacts/contest-abc-runtime-reuse-v66';O=R/'output/posterior_refinement_v67_20261129';sys.path[:0]=[str(S),str(S/'official-sdk')]
import contest_submission as app,source_score_expert as expert,stage_recovery as sr,source_denoising as dn

def load(key):
 folder=R/('output/rule_recovery_v64_20261129/sdk-rule-recovery-v64-B-linux-speed' if key=='B' else 'output/noise_residual_v65_20261129/sdk-noise-residual-v65-C-linux-release');run=json.loads((folder/'report.json').read_text());m=app.backend(key).load(R/run['rounds'][-1]['checkpoint'])
 def read(stage,split):return app.rows_data((json.loads(l) for l in (folder/stage/f'{split}.jsonl').read_text().splitlines()),m)
 return m,read,folder

def metric(y,p):
 e=p-y;s=y<=30;return dict(rmse=float(np.sqrt(np.mean(e*e))),mae=float(np.mean(abs(e))),short_rmse=float(np.sqrt(np.mean(e[s]**2))),short_mae=float(np.mean(abs(e[s]))))
