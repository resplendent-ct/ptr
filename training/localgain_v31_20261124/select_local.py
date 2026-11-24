"""Select canonical confirmed local checkpoints; no upload and no metric relaxation."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import hashlib,json,shutil,sys
from pathlib import Path
root=Path(__file__).resolve().parents[2];out=root/'output/localgain_v31_20261124';source=root/'artifacts/contest-abc-localgain-v31';sys.path[:0]=[str(source),str(source/'official-sdk')]
import contest_submission as app
sources={'A':out/'A-long-confirm/anchor20_seed42/checkpoint.npz','B':out/'B-energy/energy_seed42/checkpoint.npz','C':root/'outputs/prototypes-v26-20261122/selected-C/checkpoint.npz'}
selected=root/'outputs/localgain-v31-20261124';selected.mkdir(exist_ok=True);report={}
for key,package in [('A','cpu-a-guide-20261110-v1'),('B','cpu-b-rul-20261110-v1'),('C','cpu-c-guide-20261110-v1')]:
 parent=root/'outputs/prototypes-v26-20261122'/f'selected-{key}/checkpoint.npz';m=app.backend(key).load(parent);n=app.backend(key).load(sources[key])
 with (root/package/'public/validation.jsonl').open() as f:d=app.rows_data((json.loads(l) for l in f),m)
 before=app.measure(key,m,d);after=app.measure(key,n,d)
 assert (app.improves(key,after,before) if key!='C' else before==after)
 folder=selected/f'selected-{key}';folder.mkdir(exist_ok=True);dest=folder/'checkpoint.npz';shutil.copy2(sources[key],dest)
 row=dict(parent_metrics=before,selected_metrics=after,source_checkpoint=str(sources[key].relative_to(root)),selected_checkpoint=str(dest.relative_to(root)),sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),changed=key!='C')
 if key=='B':
  a=app.policy.regression_ranges(n.predict(d['x']),d['y']);b=app.policy.regression_ranges(m.predict(d['x']),d['y']);row['life_ranges']=dict(parent=b,selected=a);assert a[0]['mae']<=b[0]['mae']*1.03 and a[0]['rmse']<=b[0]['rmse']*1.03
 if key=='C':assert hashlib.sha256(parent.read_bytes()).hexdigest()==row['sha256']
 report[key]=row
r=dict(scope='local repeatedly used public development data, not platform hidden evaluation',datasets=report,targets={'A_accuracy':.9,'B_mae_minutes':100,'C_mae_cycles':32},C_guard='strict nonregression in all three metrics; rejected all experimental C candidates',selection='canonical seed42 after seeds42/43/44 confirmation for A and B',uploaded=False,formal_runs=0)
(out/'local-selection.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
