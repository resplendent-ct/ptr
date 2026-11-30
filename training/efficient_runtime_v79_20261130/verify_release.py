import stream_contract as v
import json,copy,hashlib,subprocess,shutil
import numpy as np
from pathlib import Path
from types import SimpleNamespace
R=v.ROOT;O=v.OUT;S=v.SOURCE;app=v.app
report=dict(image=v.NEW,image_id=v.identity(v.NEW),cases={},platform_submitted=False)
old_a=json.loads((R/'output/a_path_v57_20261128/candidate-linux-797651-recorded/report.json').read_text())['rounds'][-1]['checkpoint'].removeprefix('/workspace/')
for key,pack in v.PACKAGES.items():
 if key=='A':cp=R/old_a
 else:
  folder=(O/'sdk-efficient-runtime-v79-B-locked') if key=='B' else (O/'sdk-efficient-runtime-v79-C-runtime')
  run=folder/'report.json';rounds=json.loads(run.read_text())['rounds'];assert len(rounds)==10;cp=R/rounds[-1]['checkpoint'].removeprefix('/workspace/')
 model=app.backend(key).load(cp)
 if key=='C':
  assert model.meta['c_baseline_floor']['version']==1
  assert model.meta['input_alignment']['identity_model']['meta']['c_baseline_floor']==model.meta['c_baseline_floor']
 rows=v.contract.spaced(v.contract.rows(R/pack/'public/validation.jsonl'),24)
 if key in ('B','C'):
  paths=[json.loads(p) for p in model.meta['raw_paths']];x=app.rows_data(rows,model)['x'].copy()
  if key=='B':x[:,3]*=2
  else:
   vi=model.meta['source_support_guard']['condition']['sensor_indices'];x[:,vi]+=np.asarray(model.meta['input_alignment']['reference']['scale'])[vi]*.2
  extra=copy.deepcopy(rows)
  for row,values in zip(extra,x):
   for path,value in zip(paths,values):
    obj=row['inputs']
    for _,token in path[:-1]:obj=obj[token]
    obj[path[-1][1]]=float(value)
  rows+=extra
 if key in ('B','C'):
  # Exercise the trained inactive-route adapter through the real one-query
  # interface, including its saved/reloaded portable candidate.
  noise=folder/'noise/validation.jsonl'
  rows+=v.contract.spaced(v.contract.rows(noise),24)
 if key=='C':
  import source_score_expert as expert
  train_rows=v.contract.rows(R/pack/'public/train.jsonl')
  train_x=app.rows_data(train_rows,model)['x']
  original_rows=copy.deepcopy(rows[:24]);old_x=app.rows_data(original_rows,model)['x']
  stressed=expert.perturb('C',old_x,train_x,model,737301,.01,'gain')
  for row,values in zip(original_rows,stressed):
   for path,value in zip(paths,values):
    obj=row['inputs']
    for _,token in path[:-1]:obj=obj[token]
    obj[path[-1][1]]=float(value)
  rows+=original_rows
  critical_rows=copy.deepcopy(rows[:24]);old_x=app.rows_data(critical_rows,model)['x']
  stressed=expert.perturb('C',old_x,train_x,model,762017,.03,'gain')
  for row,values in zip(critical_rows,stressed):
   for path,value in zip(paths,values):
    obj=row['inputs']
    for _,token in path[:-1]:obj=obj[token]
    obj[path[-1][1]]=float(value)
  rows+=critical_rows
 for i,row in enumerate(rows):row['id']='verification-'+str(i)
 expected=model.predict(app.rows_data(rows,model)['x']);ids=list(range(len(rows)-1,-1,-1))+list(range(12))*2
 report['cases'][key]=v.stream(v.NEW,key,rows,ids,expected,cp.parent)
 if key=='A':report['cases'][key]['locked_v57_parity']=v.stream(v.OLD,key,rows,ids,expected,cp.parent)

 folder=O/'isolated-portable-v79-final'/key;folder.mkdir(parents=True,exist_ok=True);candidate=folder/'candidate'
 descriptor=app.package_candidate(key,cp,candidate)
 if key in ('B','C'):
  # Copy the qualified Linux library from the actual trained artifact.
  shutil.copy2(cp.parent/'_c_fast_native.so',candidate/'_c_fast_native.so')
  if '_c_fast_native.so' not in descriptor['code_paths']:descriptor['code_paths'].append('_c_fast_native.so')
  assert len(descriptor['code_paths'])+len(descriptor['checkpoint_paths'])<=64
 mounts,selected=v.contract.layout(folder/'outside',cp,'outside',artifact=candidate)
 report['cases'][key]['selected_path_contract']=v.contract.stream(v.contract.command(SimpleNamespace(docker=v.DOCKER,image=v.NEW),mounts,selected,key,descriptor,candidate),key,rows[::3],model)
 (O/'interface-verification-progress.json').write_text(json.dumps(report,indent=2));print('VERIFIED',key,flush=True)
code="import pathlib,hashlib,json;root=pathlib.Path('/app');print(json.dumps({str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc'}))"
actual=json.loads(subprocess.check_output([v.DOCKER,'run','--rm','--platform','linux/amd64','--network','none','--read-only','--entrypoint','python',v.NEW,'-c',code],text=True));old=json.loads(subprocess.check_output([v.DOCKER,'run','--rm','--platform','linux/amd64','--network','none','--read-only','--entrypoint','python',v.OLD,'-c',code],text=True));sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
expected={str(p.relative_to(S)):sha(p) for p in S.rglob('*.py') if '__pycache__' not in p.parts and not p.name.startswith('test_') and p.name!='verify_image.py'}
assert all(actual.get(n)==h for n,h in expected.items());assert not any(n.endswith(('.npz','.pkl','.joblib','.safetensors','.jsonl')) for n in actual)
assert actual['_c_fast_native.so']==old['_c_fast_native.so']

a_files=[n for n in old if n.startswith(('a_','gas_','harness_a_core/')) or n in ('gas_source_views.py','route_knowledge.json','model_identity.json')]
assert all(actual[n]==old[n] for n in a_files)
report.update(passed=True,source_files_verified=len(expected),source_sha256=expected,A_source_intact=True,A_dedicated_files_locked=a_files,native_library_sha256=actual['_c_fast_native.so'])
(O/'image-verification.json').write_text(json.dumps(report,indent=2));print('RELEASE VERIFIED',flush=True)
