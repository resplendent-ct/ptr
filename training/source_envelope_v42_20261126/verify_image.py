import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[n]='1'
import json,hashlib,subprocess
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import stream_contract as v
app=v.app;ROOT=v.ROOT;OUT=v.OUT;SRC=v.SOURCE
report=dict(image=v.NEW,image_id=v.identity(v.NEW),network='none',cases={})
for key,pack in v.PACKAGES.items():
    if key=='A':
        cp=ROOT/'outputs/efficiency-v33-20261124/selected-A/checkpoint.npz'
    else:
        name='sdk-source-envelope-v42-B-anchor-final' if key=='B' else 'sdk-report-recovery-v39-C'
        source_out=OUT if key=='B' else ROOT/'output/report_optimization_v39_20261126'
        r=json.loads((source_out/name/'report.json').read_text());cp=ROOT/r['rounds'][-1]['checkpoint']
    m=app.backend(key).load(cp);rows=v.contract.spaced(v.contract.rows(ROOT/pack/'public/validation.jsonl'),96)
    if key!='A':
        for stage in ('shift','other'):
            rows+=v.contract.spaced(v.contract.rows(source_out/name/stage/'validation.jsonl'),96)
    for i,row in enumerate(rows):row['id']='verification-'+str(i)
    data=app.rows_data(rows,m);expected=m.predict(data['x']);ids=list(range(len(rows)-1,-1,-1))+list(range(12))*2
    report['cases'][key]=v.stream(v.NEW,key,rows,ids,expected,cp.parent)
    report['cases'][key]['checkpoint']=str(cp.relative_to(ROOT))
    if key in 'AC':report[key+'_baseline_parity']=v.stream(v.OLD,key,rows,ids,expected,cp.parent)
    folder=OUT/'isolated-final'/key;folder.mkdir(parents=True,exist_ok=True)
    candidate=folder/'candidate';descriptor=app.package_candidate(key,cp,candidate)
    mounts,selected=v.contract.layout(folder/'outside',cp,'outside',artifact=candidate)
    report['cases'][key]['selected_path_contract']=v.contract.stream(v.contract.command(SimpleNamespace(docker=v.DOCKER,image=v.NEW),mounts,selected,key,descriptor,candidate),key,rows[:24],m)
    print('VERIFIED',key,flush=True)
code="import pathlib,hashlib,json;root=pathlib.Path('/app');print(json.dumps({str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc'}))"
actual=json.loads(subprocess.check_output([v.DOCKER,'run','--rm','--platform','linux/amd64','--network','none','--read-only','--entrypoint','python',v.NEW,'-c',code],text=True))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
expected={str(p.relative_to(SRC)):sha(p) for p in SRC.rglob('*.py') if '__pycache__' not in p.parts and not p.name.startswith('test_') and p.name!='verify_image.py'}
assert all(actual.get(n)==h for n,h in expected.items())
assert not any(n.endswith(('.npz','.pkl','.joblib','.safetensors','.jsonl')) for n in actual)
report.update(passed=True,source_files_verified=len(expected),source_sha256=expected)
(OUT/'image-verification.json').write_text(json.dumps(report,indent=2)+'\n')
