"""Development sweep against all 739 previously inspected public cases."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import sys,json,time,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];SRC=Path(os.environ.get('PTR_C_SOURCE',str(ROOT/'artifacts/contest-abc-c-speed-v49')));OUT=ROOT/'output/c_speed_v49_20261127'
sys.path[:0]=[str(SRC),str(SRC/'official-sdk')]
import contest_submission as app
helpers={'__file__':str(ROOT/'training/baseline_guard_v46_20261127/common.py')}
exec((ROOT/'training/baseline_guard_v46_20261127/common.py').read_text().replace("SRC=ROOT/'artifacts/contest-abc-baseline-guard-v46'","SRC=Path(os.environ.get('PTR_C_SOURCE',str(ROOT/'artifacts/contest-abc-c-speed-v49')))"),helpers)
base=ROOT/'cpu-c-guide-20261110-v1';b=app.backend('C').load(base/'checkpoint.npz')
d={s:app.rows_data([json.loads(l) for l in (base/'public'/f'{s}.jsonl').read_text().splitlines()],b) for s in ('train','validation')}
cp=Path(sys.argv[1]);tag=sys.argv[2];m=app.backend('C').load(cp);cases=[]
for name in ('linux-development-results.json','linux-confirmation-results.json','portable-fresh-results.json'):
 cases.extend(json.loads((ROOT/'output/robust_native_v47_20261127'/name).read_text())['cases'])
assert len(cases)==739
result=dict(scope='Previously inspected public cases; development evidence, not hidden evaluation.',validation_protocol='quantized_and_unquantized_v2',checkpoint=str(cp),checkpoint_sha256=hashlib.sha256(cp.read_bytes()).hexdigest(),cases=[])
tick=time.process_time()
for i,r in enumerate(cases):
 q=helpers['transform'](d['validation']['x'],d['train']['x'],b,r['seed'],r['magnitude'],r['kind'],r['legacy'])
 if r.get('quantized'):
  q=q.copy();vi=np.array(m.meta['source_support_guard']['condition']['sensor_indices']);resolution=np.array(m.meta['source_robust_native']['source_resolution']);use=resolution>0
  q[:,vi[use]]=np.rint(q[:,vi[use]]/resolution[use])*resolution[use]
 actual_baseline=helpers['metrics'](b.predict(q),d['validation']['y'])
 np.testing.assert_allclose(actual_baseline['rmse'],r['metrics']['baseline']['rmse'],rtol=1e-12,atol=1e-9)
 metrics=helpers['metrics'](m.predict(q),d['validation']['y'])
 row={k:r[k] for k in ('seed','magnitude','kind','legacy')};row['quantized']=r.get('quantized',False);row['metrics']=dict(r['metrics'],baseline=actual_baseline,v49=metrics);result['cases'].append(row)
 if (i+1)%25==0 or i+1==len(cases):
  result['cpu']=time.process_time()-tick;result['baseline_failures']=[j for j,z in enumerate(result['cases']) if z['metrics']['v49']['rmse']>z['metrics']['baseline']['rmse']+1e-9]
  (OUT/(tag+'-739.json')).write_text(json.dumps(result,indent=2));print(tag,i+1,'bad',len(result['baseline_failures']),'cpu',result['cpu'],flush=True)
result['aggregate']={name:{metric:dict(mean=float(np.mean([r['metrics'][name][metric] for r in result['cases']])),worst=float(np.max([r['metrics'][name][metric] for r in result['cases']]))) for metric in ('rmse','mae','nasa_score')} for name in ('baseline','v47','v49')}
(OUT/(tag+'-739.json')).write_text(json.dumps(result,indent=2));print('COMPLETE',tag,result['aggregate'],flush=True)
