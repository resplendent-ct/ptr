"""Frozen-candidate external diagnostic requested after v15/v16 training.

No fitting, calibration, ranking, checkpoint replacement or audit file access.
Each checkpoint uses its own original runtime in a fresh process.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import json,hashlib,sys,subprocess
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'output/external_validation_20261120/v15-v16-followup'
EXT=ROOT/'data/external-validation-20261120'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,d):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
def freeze():
    target=OUT/'frozen-models.json'
    if target.exists():raise FileExistsError(target)
    prior=read(ROOT/'output/external_validation_20261120/model-evaluation/results.json')
    models=[]
    for r in prior['results']:
        if r['name'] in ('official_baseline','v13_source_parent') or (r['task']=='B' and r['name']=='v12_final'):
            models.append(dict(task=r['task'],name=r['name'],path=r['path'],sha256=r['sha256'],runtime='artifacts/contest-abc-historical-v13',prior_metrics=r['metrics']))
    completed=read(ROOT/'output/continuation_averaging_v15_20261120/completion.json')
    for label,field,package in [('v15_direct_seed42','aggregate_best','artifacts/contest-abc-averaging-v15'),('v16_residual_seed42','more_balanced','artifacts/contest-abc-trust-v16')]:
        chosen=completed['B'][field]['checkpoint'];models.append(dict(task='B',name=label,**chosen,runtime=package))
    for m in models:assert sha(ROOT/m['path'])==m['sha256']
    manifests={k:read(EXT/k/'manifest.json') for k in 'BC'}
    files={k:manifests[k]['splits']['validation'] for k in 'BC'}
    for k in 'BC':assert sha(ROOT/files[k]['path'])==files[k]['sha256']
    runtimes={m['runtime']:{str(p.relative_to(ROOT/m['runtime'])):sha(p) for p in sorted((ROOT/m['runtime']).rglob('*.py')) if '__pycache__' not in p.parts and not p.name.startswith('test_')} for m in models}
    write(target,dict(frozen_at=datetime.now(timezone.utc).isoformat(),models=models,validation_files=files,runtime_sha256=runtimes,script_sha256=sha(Path(__file__)),source_commit='f882219e3c76822a87526db56da75c62993ef655',
        original_development_selection_unchanged=True,reason='User asks whether new external validation improved. Evaluate the already frozen seed42 candidates only, with exact previous baselines for comparison.',
        external_fit_allowed=False,calibration_allowed=False,selection_allowed=False,audit_evaluated=False,platform_submitted=False))
    print('Frozen external roster:',len(models))
def worker(index):
    reg=read(OUT/'frozen-models.json');m=reg['models'][index];key=m['task'];pkg=ROOT/m['runtime']
    sys.path[:0]=[str(pkg),str(pkg/'official-sdk')]
    import numpy as np
    import contest_submission as app
    assert sha(Path(__file__))==reg['script_sha256'];assert sha(ROOT/m['path'])==m['sha256']
    for p,h in reg['runtime_sha256'][m['runtime']].items():assert sha(pkg/p)==h
    info=reg['validation_files'][key];assert sha(ROOT/info['path'])==info['sha256']
    model=app.backend(key).load(ROOT/m['path']);rows=[json.loads(l) for l in (ROOT/info['path']).read_text().splitlines()];d=app.rows_data(rows,model)
    pred=model.predict(d['x']);assert np.isfinite(pred).all();error=pred-d['y'];groups=[]
    for name in np.unique(d['groups']):
        take=d['groups']==name;e=error[take]
        groups.append(dict(device=name,rows=int(take.sum()),rmse=float(np.sqrt(np.mean(e**2))),mae=float(np.mean(abs(e))),bias=float(e.mean())))
    metrics=dict(rmse=float(np.sqrt(np.mean(error**2))),mae=float(np.mean(abs(error))),bias=float(error.mean()),device_mean_rmse=float(np.mean([g['rmse'] for g in groups])),worst_device_rmse=max(g['rmse'] for g in groups))
    if m.get('prior_metrics'):
        for k,v in m['prior_metrics'].items():assert np.isclose(metrics[k],v,rtol=1e-12,atol=1e-9),(m['name'],k,metrics[k],v)
    print(json.dumps(dict(**m,rows=len(pred),metrics=metrics,groups=groups)))
def score():
    target=OUT/'results.json'
    if target.exists():raise FileExistsError('External diagnostic already scored; never overwrite or retune')
    reg=read(OUT/'frozen-models.json');results=[]
    for i,m in enumerate(reg['models']):
        run=subprocess.run([sys.executable,str(Path(__file__)),'worker',str(i)],cwd=ROOT,capture_output=True,text=True,check=True)
        r=json.loads(run.stdout);results.append(r);print(json.dumps({k:r[k] for k in ('task','name','metrics')}),flush=True)
    write(target,dict(frozen_models_sha256=sha(OUT/'frozen-models.json'),results=results,source_training_performed=False,selection_performed=False,calibration_performed=False,audit_evaluated=False,platform_submitted=False,
        interpretation='External validation diagnostic, not an IID test. FEMTO window lengths and PHM08 operating-condition shifts differ from original data. Existing validation scores were already inspected in v13; reserved audit remains untouched.'))
if __name__=='__main__':
    if sys.argv[1]=='worker':worker(int(sys.argv[2]))
    else:{'freeze':freeze,'score':score}[sys.argv[1]]()
