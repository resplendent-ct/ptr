import json,hashlib,zipfile,tarfile,subprocess,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'output/worst_efficiency_v35_20261125';SRC=ROOT/'artifacts/contest-abc-worst-efficiency-v35';OLD=ROOT/'artifacts/contest-abc-stage-recovery-v34';docker='/Applications/Docker.app/Contents/Resources/bin/docker'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
summary=json.loads((OUT/'summary.json').read_text());verify=json.loads((OUT/'linux-verification.json').read_text());assert verify['passed'] and summary['confirmation_algorithm_unchanged']
for name in ('tests-final-native.log','tests-final-linux.log'):
 text=(OUT/name).read_text();assert 'Ran 144 tests' in text and text.strip().endswith('OK')
clean=json.loads((OUT/'clean-verification.json').read_text());assert all(x['frozen_bitwise_equal'] and all(v['all_selected_checkpoints_bitwise_equal'] for v in x['adapted'].values()) for x in clean.values());assert json.loads((OUT/'B-short-life-guard.json').read_text())['passed']
sdk=lambda p:{str(f.relative_to(p/'official-sdk')):sha(f) for f in (p/'official-sdk').rglob('*') if f.is_file() and '__pycache__' not in f.parts and f.suffix!='.pyc' and f.name!='.DS_Store'}
assert sdk(SRC)==sdk(OLD)
tag='ptr-harness:worst-efficiency-v35-sdk104';info=json.loads(subprocess.check_output([docker,'image','inspect',tag],text=True))[0];assert info['Id']==verify['image_id'] and info['Os']=='linux' and info['Architecture']=='amd64'
code="import pathlib,hashlib,json;root=pathlib.Path('/app');print(json.dumps({str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc'}))"
files=json.loads(subprocess.check_output([docker,'run','--rm','--platform','linux/amd64','--network','none','--read-only','--entrypoint','python',tag,'-c',code],text=True));expected={str(p.relative_to(SRC)):sha(p) for p in SRC.rglob('*.py') if '__pycache__' not in p.parts and not p.name.startswith('test_') and p.name!='verify_image.py'}
for name,digest in expected.items():assert files.get(name)==digest,name
assert files['README.md']==sha(SRC/'README.md');assert not any(n.endswith(('.npz','.pkl','.joblib','.safetensors')) for n in files)
tar=ROOT/'artifacts/ptr-harness-worst-efficiency-v35-sdk104.tar'
with tarfile.open(tar) as t:
 manifest=json.load(t.extractfile('manifest.json'));assert len(manifest)==1 and manifest[0]['RepoTags']==[tag]
 config=json.load(t.extractfile(manifest[0]['Config']));assert config['os']=='linux' and config['architecture']=='amd64'
 for m in t.getmembers():
  if m.isfile() and m.name.startswith('blobs/sha256/'):
   assert hashlib.sha256(t.extractfile(m).read()).hexdigest()==m.name.rsplit('/',1)[1]
 freeze=json.loads((OUT/'confirmation-freeze.json').read_text());assert all(sha(SRC/n)==d for n,d in freeze['source'].items())
delivery=OUT/'delivery-evidence';delivery.mkdir(exist_ok=True)
for pattern in ('*-confirm*/report.json','sdk-*/report.json','worst-efficiency-v35-*-dev2/report.json'):
 for p in OUT.glob(pattern):
  r=json.loads(p.read_text());rr=[]
  for x in r['rounds']:
   kept={k:v for k,v in x.items() if k in ('round','stage','family','before','after','clean_anchor','checkpoint','sha256','training_wall_seconds','training_process_cpu_seconds','upload_bytes','context_bytes','projection')}
   kept['training']={k:v for k,v in (x.get('training') or {}).items() if k in ('epochs','best_epoch','total_seconds','seconds','parent','selected','parameters_changed','optimizer_steps_changed')};rr.append(kept)
  (delivery/(p.parent.name+'.json')).write_text(json.dumps(dict(source=str(p.relative_to(ROOT)),source_sha256=sha(p),rounds=rr),indent=2))
archive=ROOT/'artifacts/ptr-worst-efficiency-v35-source.zip'
evidence=[OUT/n for n in ('summary.json','confirmation-freeze.json','clean-verification.json','B-short-life-guard.json','linux-verification.json','tests-final-native.log','tests-final-linux.log')]+list(delivery.glob('*.json'))
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
 for folder in (SRC,Path(__file__).parent):
  for p in sorted(folder.rglob('*')):
   if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc' and p.name!='.DS_Store':z.write(p,p.relative_to(ROOT))
 for p in evidence+[ROOT/'docs/v35最差阶段与资源效率.md',ROOT/'output/pdf/ptr-v35-submission.pdf']:z.write(p,p.relative_to(ROOT))
with zipfile.ZipFile(archive) as z:assert z.testzip() is None
result=dict(status='verified_ready_for_one_formal_run',unresolved=['B hard development shift remains above 103% recovery threshold','Switch-instant shock unchanged','A state/candidate transfer increases'],image=tag,image_id=info['Id'],python_files_verified=len(expected),sdk_files_unchanged=len(sdk(SRC)),archive=str(archive.relative_to(ROOT)),archive_sha256=sha(archive),archive_bytes=archive.stat().st_size,tar=str(tar.relative_to(ROOT)),tar_sha256=sha(tar),tar_bytes=tar.stat().st_size,pdf='output/pdf/ptr-v35-submission.pdf',pdf_sha256=sha(ROOT/'output/pdf/ptr-v35-submission.pdf'),source_sha256=expected,formal_run_authorization='User 2026-11-25: 修复好后提交一次正式运行',formal_runs_started=0,local_paid_calls=0)
(OUT/'delivery.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='source_sha256'},indent=2))
