import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];PKG=ROOT/'artifacts/contest-abc-experts-v12';sys.path[:0]=[str(PKG),str(PKG/'official-sdk')]
import contest_submission as app
out=Path(__file__).resolve().parent;folder=out/'C-start';folder.mkdir(exist_ok=True)
model=app.backend('C').load(ROOT/'cpu-c-guide-20261110-v1/checkpoint.npz');data={s:app.rows_data([json.loads(l) for l in (ROOT/'cpu-c-guide-20261110-v1/public'/(s+'.jsonl')).read_text().splitlines()],model) for s in ('train','validation')};plan=app.plans_for('C',model,data['train'])['condition_capacity']
r=app.execute('C',model,data['train'],data['validation'],plan,folder,600);r['plan']=plan;app.write_json(folder/'training.json',r);print(json.dumps({k:r[k] for k in ['parent','selected','epochs','best_epoch','seconds']},indent=2))
