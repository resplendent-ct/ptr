"""Frozen new public stress cases; no fitting, tuning, or model selection."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[name]='1'
import sys,json,hashlib,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'output/c_speed_v49_20261127'
helpers={'__file__':str(ROOT/'training/baseline_guard_v46_20261127/common.py')}
exec((ROOT/'training/baseline_guard_v46_20261127/common.py').read_text().replace("SRC=ROOT/'artifacts/contest-abc-baseline-guard-v46'","SRC=Path(os.environ.get('PTR_C_SOURCE',str(ROOT/'artifacts/contest-abc-c-speed-v49')))"),helpers)
app=helpers['app'];metrics=helpers['metrics'];transform=helpers['transform']
cp=ROOT/sys.argv[1]
reference=ROOT/'output/robust_native_v47_20261127/sdk-robust-native-v47-C-versus47/1/candidate/checkpoint.npz'
base=ROOT/'cpu-c-guide-20261110-v1'
freeze=OUT/'fresh-freeze.json'
if sys.argv[-1]=='--freeze':
    cases=[dict(seed=s,magnitude=m,kind=k,legacy=False,quantized=q) for s in (503101,509123,521147) for m in (.015,.075,.29,.6) for k in ('offset','gain','noise','student_noise','drop_sensor','sparse_offset') for q in (False,True)]
    record=dict(checkpoint=str(cp.relative_to(ROOT)),checkpoint_sha256=hashlib.sha256(cp.read_bytes()).hexdigest(),reference_sha256=hashlib.sha256(reference.read_bytes()).hexdigest(),cases=cases,scope='New public synthetic stress cases fixed before evaluation; not hidden platform data.')
    with freeze.open('x') as f:json.dump(record,f,indent=2)
    print('FROZEN',len(cases));sys.exit()
record=json.loads(freeze.read_text());portable=os.environ.get('FRESH_PORTABLE')=='1'
if not portable:assert hashlib.sha256(cp.read_bytes()).hexdigest()==record['checkpoint_sha256']
result_name='fresh-linux-results.json' if portable else 'fresh-results.json'
b=app.backend('C').load(base/'checkpoint.npz');m=app.backend('C').load(cp);old=app.backend('C').load(reference)
d={s:app.rows_data([json.loads(l) for l in (base/'public'/f'{s}.jsonl').read_text().splitlines()],b) for s in ('train','validation')}
result=dict(freeze=record,evaluation_checkpoint=str(cp),evaluation_sha256=hashlib.sha256(cp.read_bytes()).hexdigest(),portable_runtime=portable,cases=[]);tick=time.process_time()
for i,r in enumerate(record['cases']):
    q=transform(d['validation']['x'],d['train']['x'],b,r['seed'],r['magnitude'],r['kind'],r['legacy'])
    if r['quantized']:
        q=q.copy();indices=np.array(m.meta['source_support_guard']['condition']['sensor_indices']);resolution=np.array(m.meta['source_robust_native']['source_resolution']);use=resolution>0
        q[:,indices[use]]=np.rint(q[:,indices[use]]/resolution[use])*resolution[use]
    row=dict(r,metrics={name:metrics(model.predict(q),d['validation']['y']) for name,model in [('baseline',b),('v47',old),('v49',m)]});result['cases'].append(row)
    if (i+1)%12==0:
        result['cpu_seconds']=time.process_time()-tick
        (OUT/result_name).write_text(json.dumps(result,indent=2));print(i+1,'/',len(record['cases']),flush=True)
result['aggregate']={name:{metric:dict(mean=float(np.mean([r['metrics'][name][metric] for r in result['cases']])),worst=float(np.max([r['metrics'][name][metric] for r in result['cases']]))) for metric in ('rmse','mae','nasa_score')} for name in ('baseline','v47','v49')}
result['baseline_rmse_failures']=[i for i,r in enumerate(result['cases']) if r['metrics']['v49']['rmse']>r['metrics']['baseline']['rmse']+1e-9]
result['aggregate_noregression']={metric:{stat:result['aggregate']['v49'][metric][stat]<=result['aggregate']['v47'][metric][stat] for stat in ('mean','worst')} for metric in ('rmse','mae','nasa_score')}
(OUT/result_name).write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k not in ('cases','freeze')},indent=2))
