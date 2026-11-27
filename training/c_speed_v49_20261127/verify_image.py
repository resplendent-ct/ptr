import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[n]='1'
import json,hashlib,subprocess,copy
from pathlib import Path
import shutil
from types import SimpleNamespace
import numpy as np
import stream_contract as v
app=v.app;ROOT=v.ROOT;OUT=v.OUT;SRC=v.SOURCE
report=dict(image=v.NEW,image_id=v.identity(v.NEW),network='none',cases={})
compiled=subprocess.check_output([v.DOCKER,'run','--rm','--platform','linux/amd64','--network','none','--read-only','--entrypoint','python',v.NEW,'-c',"import c_fast_predict;assert c_fast_predict._run is not None;assert c_fast_predict._packed_forest_run is not None;print('native-loaded')"],text=True);assert 'native-loaded' in compiled
def multiply(value,factor):
 if isinstance(value,dict):return {k:multiply(v,factor) for k,v in value.items()}
 if isinstance(value,list):return [multiply(v,factor) for v in value]
 return value*factor
for key,pack in v.PACKAGES.items():
 if key=='A':cp=ROOT/'outputs/efficiency-v33-20261124/selected-A/checkpoint.npz'
 elif key=='B':
  r=json.loads((ROOT/'output/resource_recovery_v45_20261127/sdk-resource-recovery-v45-grid-B-timing2/report.json').read_text());cp=ROOT/r['rounds'][-1]['checkpoint']
 else:
  r=json.loads((ROOT/'output/robust_native_v47_20261127/sdk-c-speed-v49-C-linux/report.json').read_text());cp=ROOT/r['rounds'][-1]['checkpoint']
 m=app.backend(key).load(cp);clean=v.contract.spaced(v.contract.rows(ROOT/pack/'public/validation.jsonl'),24);rows=copy.deepcopy(clean)
 if key!='A':
  for factor in (.97,1.04):
   shifted=copy.deepcopy(clean)
   for row in shifted:
    field='sensors' if key=='C' else 'features';row['inputs'][field]=multiply(row['inputs'][field],factor)
   rows+=shifted
 for i,row in enumerate(rows):row['id']='verification-'+str(i)
 data=app.rows_data(rows,m);expected=m.predict(data['x']);ids=list(range(len(rows)-1,-1,-1))+list(range(12))*2
 report['cases'][key]=v.stream(v.NEW,key,rows,ids,expected,cp.parent);report['cases'][key]['checkpoint']=str(cp.relative_to(ROOT))
 if key in ('A','B'):report[key+'_baseline_parity']=v.stream(v.OLD,key,rows,ids,expected,cp.parent)
 folder=OUT/'isolated-portable-release'/key;folder.mkdir(parents=True,exist_ok=True);candidate=folder/'candidate';descriptor=app.package_candidate(key,cp,candidate)
 if key=='C':shutil.copy2(cp.parent/'_c_fast_native.so',candidate/'_c_fast_native.so')
 mounts,selected=v.contract.layout(folder/'outside',cp,'outside',artifact=candidate)
 report['cases'][key]['selected_path_contract']=v.contract.stream(v.contract.command(SimpleNamespace(docker=v.DOCKER,image=v.NEW),mounts,selected,key,descriptor,candidate),key,rows[:24],m)
 print('VERIFIED',key,flush=True)
code="import pathlib,hashlib,json;root=pathlib.Path('/app');print(json.dumps({str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc'}))"
actual=json.loads(subprocess.check_output([v.DOCKER,'run','--rm','--platform','linux/amd64','--network','none','--read-only','--entrypoint','python',v.NEW,'-c',code],text=True))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();expected={str(p.relative_to(SRC)):sha(p) for p in SRC.rglob('*.py') if '__pycache__' not in p.parts and not p.name.startswith('test_') and p.name!='verify_image.py'}
assert all(actual.get(n)==h for n,h in expected.items());assert not any(n.endswith(('.npz','.pkl','.joblib','.safetensors','.jsonl')) for n in actual)
report.update(passed=True,source_files_verified=len(expected),source_sha256=expected)
# Count frozen copies and conservatively include unique numeric geometry.
guards=[]
def geometry_count(value,seen):
 if isinstance(value,dict):
  if 'nodes' in value and 'roots' in value:
   digest=hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()
   if digest in seen:return 0
   seen.add(digest)
   return 2*sum(row[1]>=0 for row in value['nodes'])+len(value['roots'])+1
  digest=hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()
  if digest in seen:return 0
  seen.add(digest)
  return sum(geometry_count(x,seen) for k,x in value.items() if k not in ('params','shared_sha256'))
 if isinstance(value,list):return sum(geometry_count(x,seen) for x in value)
 return int(isinstance(value,(int,float,bool)))
rounds=json.loads((ROOT/'output/robust_native_v47_20261127/sdk-c-speed-v49-C-linux/report.json').read_text())['rounds']
for row in rounds:
 cp=ROOT/row['checkpoint'];model=app.backend('C').load(cp);extra=geometry_count(model.meta,set())+model.mean.size+model.scale.size
 count=row['effective_parameters']+extra
 assert count<=100000,(row['round'],count)
 guards.append(dict(round=row['round'],effective_weights=row['effective_parameters'],numeric_geometry_upper_bound=extra,conservative_total=count,checkpoint_bytes=cp.stat().st_size))
report['resource_guard']=dict(passed=True,rounds=guards,max_conservative_total=max(r['conservative_total'] for r in guards))
for name in ['c_native_source_views.json','model_identity.json','route_knowledge.json','sdk-provenance.json']:assert actual[name]==sha(SRC/name)
report['curriculum_sha256']=sha(SRC/'c_native_source_views.json')
(OUT/'image-verification.json').write_text(json.dumps(report,indent=2)+'\n')
