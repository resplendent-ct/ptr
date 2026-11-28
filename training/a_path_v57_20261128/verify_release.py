import stream_contract as v
import json,copy,hashlib,subprocess,shutil,inspect
import numpy as np
from pathlib import Path
from types import SimpleNamespace
PARENTS={'A': 'output/robust_native_v47_20261127/sdk-a-recovery-v52-A-v52-final/1/candidate/checkpoint.npz', 'B': 'output/resource_recovery_v45_20261127/sdk-resource-recovery-v45-grid-B-timing2/2/candidate/checkpoint.npz', 'C': 'output/robust_native_v47_20261127/sdk-robust-recovery-v50-C-v50-paired/1/candidate/checkpoint.npz'}
ROOT=v.ROOT;OUT=v.OUT;SRC=v.SOURCE;app=v.app
report=dict(image=v.NEW,image_id=v.identity(v.NEW),network='none',cases={})
for key,pack in v.PACKAGES.items():
 cp=ROOT/PARENTS[key]
 if key=='C':cp=ROOT/json.loads((ROOT/'output/bc_consistency_v55_20261128/sdk-conditional-recovery-v55-C-linuxfinal/report.json').read_text())['rounds'][-1]['checkpoint'].removeprefix('/workspace/')
 if key=='A':cp=ROOT/json.loads((OUT/'candidate-linux-797651-recorded/report.json').read_text())['rounds'][-1]['checkpoint'].removeprefix('/workspace/')
 assert Path(inspect.getfile(app.backend(key))).resolve().is_relative_to(SRC.resolve())
 model=app.backend(key).load(cp);rows=v.contract.spaced(v.contract.rows(ROOT/pack/'public/validation.jsonl'),24)
 if key=='C':
  import condition_calibration as cc
  original=copy.deepcopy(rows);x=app.rows_data(rows,model)['x'];state=model.meta['input_alignment'];paths=[json.loads(p) for p in model.meta['raw_paths']]
  for entry in [state]+state.get('memories',[]):
   cond=entry['conditional'];labels=cc.labels(x,cond['geometry']);q=(x-np.asarray(cond['offset'])[labels])/np.asarray(cond['gain'])[labels];changed=copy.deepcopy(original)
   for row,values in zip(changed,q):
    for path,value in zip(paths,values):row['inputs'][path[0][1]][path[1][1]]=float(value)
   rows+=changed
 for i,row in enumerate(rows):row['id']='verification-'+str(i)
 expected=model.predict(app.rows_data(rows,model)['x']);ids=list(range(len(rows)-1,-1,-1))+list(range(12))*2
 report['cases'][key]=v.stream(v.NEW,key,rows,ids,expected,cp.parent)
 if key!='A':report['cases'][key]['old_image_parity']=v.stream(v.OLD,key,rows,ids,expected,cp.parent)
 folder=OUT/'isolated-portable-v57'/key;folder.mkdir(parents=True,exist_ok=True);candidate=folder/'candidate';descriptor=app.package_candidate(key,cp,candidate)
 if key=='C':shutil.copy2(cp.parent/'_c_fast_native.so',candidate/'_c_fast_native.so')
 mounts,selected=v.contract.layout(folder/'outside',cp,'outside',artifact=candidate)
 report['cases'][key]['selected_path_contract']=v.contract.stream(v.contract.command(SimpleNamespace(docker=v.DOCKER,image=v.NEW),mounts,selected,key,descriptor,candidate),key,rows[::3],model)
 (OUT/'interface-verification-progress.json').write_text(json.dumps(report,indent=2))
 print('VERIFIED',key,flush=True)
code="import pathlib,hashlib,json;root=pathlib.Path('/app');print(json.dumps({str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc'}))"
actual=json.loads(subprocess.check_output([v.DOCKER,'run','--rm','--platform','linux/amd64','--network','none','--read-only','--entrypoint','python',v.NEW,'-c',code],text=True))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();expected={str(p.relative_to(SRC)):sha(p) for p in SRC.rglob('*.py') if '__pycache__' not in p.parts and not p.name.startswith('test_') and p.name!='verify_image.py'}
assert all(actual.get(n)==h for n,h in expected.items()),{n:actual.get(n) for n,h in expected.items() if actual.get(n)!=h};assert not any(n.endswith(('.npz','.pkl','.joblib','.safetensors','.jsonl')) for n in actual)
report.update(passed=True,source_files_verified=len(expected),source_sha256=expected)
def geometry_count(value,seen):
 if isinstance(value,dict):
  if 'nodes' in value and 'roots' in value:
   digest=hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()
   if digest in seen:return 0
   seen.add(digest);return 2*sum(row[1]>=0 for row in value['nodes'])+len(value['roots'])+1
  digest=hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()
  if digest in seen:return 0
  seen.add(digest);return sum(geometry_count(x,seen) for k,x in value.items() if k not in ('params','shared_sha256'))
 if isinstance(value,list):return sum(geometry_count(x,seen) for x in value)
 return int(isinstance(value,(int,float,bool)))
guards=[]
from a_margin_guard import effective_count
for name in ['candidate-787639-recorded','candidate-linux-797651-recorded']:
 for row in json.loads((OUT/name/'report.json').read_text())['rounds']:
  cp=ROOT/row['checkpoint'].removeprefix('/workspace/');model=app.backend('A').load(cp);count=effective_count(model)
  assert count<=100000 and cp.stat().st_size<=16*1024**2
  guards.append(dict(run=name,effective_weights=count,checkpoint_bytes=cp.stat().st_size))
report['resource_guard']=dict(passed=True,rounds=guards,max_effective_weights=max(r['effective_weights'] for r in guards),max_checkpoint_bytes=max(r['checkpoint_bytes'] for r in guards))
old=json.loads(subprocess.check_output([v.DOCKER,'run','--rm','--platform','linux/amd64','--network','none','--read-only','--entrypoint','python',v.OLD,'-c',code],text=True))
report['locked_native_library_sha256']=actual['_c_fast_native.so'];assert old['_c_fast_native.so']==actual['_c_fast_native.so']
depcode="import sys,numpy,scipy,sklearn,json;print(json.dumps([sys.version,numpy.__version__,scipy.__version__,sklearn.__version__]))"
deps={tag:json.loads(subprocess.check_output([v.DOCKER,'run','--rm','--platform','linux/amd64','--network','none','--read-only','--entrypoint','python',im,'-c',depcode],text=True)) for tag,im in [('old',v.OLD),('new',v.NEW)]}
assert deps['old']==deps['new'];report['locked_dependencies']=deps['new']
for name in ['c_native_source_views.json','model_identity.json','route_knowledge.json','sdk-provenance.json']:assert actual[name]==sha(SRC/name)
report['metadata_sha256']={name:sha(SRC/name) for name in ['c_native_source_views.json','model_identity.json','route_knowledge.json','sdk-provenance.json']}
(OUT/'image-verification.json').write_text(json.dumps(report,indent=2)+'\n')
