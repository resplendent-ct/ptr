import json,hashlib,zipfile,tarfile,subprocess,re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'output/recovery_qwen_v38_20261125';SRC=ROOT/'artifacts/contest-abc-recovery-qwen-v38';OLD=ROOT/'artifacts/contest-abc-score-aligned-v37';docker='/Applications/Docker.app/Contents/Resources/bin/docker'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_text())
s=read(OUT/'summary.json');v=read(OUT/'linux-verification.json');assert s['final_source_unchanged'] and v['passed']
for name in ('guard-verification.json','sdk-verification.json'):assert read(OUT/name)['passed']
for name in ('tests-final-native.log','tests-final-linux.log'):
 t=(OUT/name).read_text();assert 'Ran 161 tests' in t and t.strip().endswith('OK')
assert read(OUT/'pdf-verification.json')['visually_reviewed']
sdk=lambda p:{str(f.relative_to(p/'official-sdk')):sha(f) for f in (p/'official-sdk').rglob('*') if f.is_file() and '__pycache__' not in f.parts and f.suffix!='.pyc' and f.name!='.DS_Store'}
assert sdk(SRC)==sdk(OLD)
tag='ptr-harness:recovery-qwen-v38-sdk104';info=json.loads(subprocess.check_output([docker,'image','inspect',tag],text=True))[0];assert info['Id']==v['image_id'] and info['Architecture']=='amd64' and info['Os']=='linux'
code="import pathlib,hashlib,json;root=pathlib.Path('/app');print(json.dumps({str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc'}))"
files=json.loads(subprocess.check_output([docker,'run','--rm','--platform','linux/amd64','--network','none','--read-only','--entrypoint','python',tag,'-c',code],text=True));expected={str(p.relative_to(SRC)):sha(p) for p in SRC.rglob('*.py') if '__pycache__' not in p.parts and not p.name.startswith('test_') and p.name!='verify_image.py'}
for n,h in expected.items():assert files.get(n)==h,n
for n in ('README.md','model_identity.json'):assert files[n]==sha(SRC/n)
assert not any(n.endswith(('.npz','.pkl','.joblib','.safetensors','.jsonl')) for n in files)
freeze=read(OUT/'final-source-freeze.json');assert all(sha(SRC/f)==h for f,h in freeze['source'].items())
tar=ROOT/'artifacts/ptr-harness-recovery-qwen-v38-sdk104.tar'
with tarfile.open(tar) as t:
 manifest=json.load(t.extractfile('manifest.json'));assert len(manifest)==1 and manifest[0]['RepoTags']==[tag]
 config=json.load(t.extractfile(manifest[0]['Config']));assert config['os']=='linux' and config['architecture']=='amd64'
 for m in t.getmembers():
  if m.isfile() and m.name.startswith('blobs/sha256/'):assert hashlib.sha256(t.extractfile(m).read()).hexdigest()==m.name.rsplit('/',1)[1]
evidence=OUT/'delivery-evidence';evidence.mkdir(exist_ok=True)
for pattern in ('*-confirm*/report.json','sdk-*/report.json','replay-*-start/report.json','repaired-live-sdk-*/report.json','live-sdk-*/report.json'):
 for p in sorted(OUT.glob(pattern)):
  r=read(p);rows=[]
  for x in r['rounds']:
   keep={k:v for k,v in x.items() if k not in ('diagnosis','route_evidence','training','experiments')};keep['training']={k:v for k,v in (x.get('training') or {}).items() if k in ('epochs','best_epoch','total_seconds','seconds','parent','selected','course_max_experiments','risk_preservation_search')};rows.append(keep)
  phase='rejected-floor' if p.parent.name.startswith('recovery-qwen-v38-') and '-confirm' in p.parent.name else 'v37-predictor-reference' if p.parent.name.startswith('score-aligned-v37-') else 'final-sdk' if p.parent.name.startswith(('sdk-','replay-','repaired-live')) else 'pre-prompt-repair'
  (evidence/(p.parent.name+'.json')).write_text(json.dumps(dict(phase=phase,source=str(p.relative_to(ROOT)),source_sha256=sha(p),scope=r.get('scope'),rounds=rows),indent=2)+'\n')
qwen=OUT/'qwen-evidence.json';qwen.write_text(json.dumps(dict(scope='Real local sampling; all raw receipts retained locally, no official call IDs',summary=s['qwen'],requests=[dict(name=p.name,sha256=sha(p),request=read(p)) for p in sorted((OUT/'qwen').glob('request-*.json')) if re.fullmatch(r'request-\d\d-[a-z]+\.json',p.name)],predispatch_reconciliation=read(OUT/'qwen/request-01-advice.reconciliation.json')),indent=2,ensure_ascii=False)+'\n')
names=('summary.json','final-source-freeze.json','rejected-floor-freeze.json','final-predictor-decision.json','guard-verification.json','sdk-verification.json','linux-verification.json','tests-final-native.log','tests-final-linux.log','pdf-verification.json','qwen-evidence.json')
inputs=[]
for folder in (SRC,Path(__file__).parent):
 inputs.extend(p for p in sorted(folder.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc' and p.name!='.DS_Store')
inputs += [OUT/n for n in names]+sorted(evidence.glob('*.json'))+[ROOT/'docs/v38真实Qwen规划修复与正式提交.md',ROOT/'output/pdf/ptr-v38-submission.pdf']
for p in inputs:
 assert p.suffix not in ('.npz','.pkl','.joblib','.safetensors','.jsonl','.tar')
 if p.suffix in ('.py','.json','.md','.log','.txt'):assert not re.search(rb'trio_[A-Za-z0-9]{20,}',p.read_bytes()),p
archive=ROOT/'artifacts/ptr-recovery-qwen-v38-source.zip'
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
 for p in inputs:z.write(p,p.relative_to(ROOT))
with zipfile.ZipFile(archive) as z:assert z.testzip() is None
result=dict(status='verified_ready_for_one_formal_run',model='Qwen/Qwen3.8-27B',image=tag,image_id=info['Id'],python_files_verified=len(expected),sdk_files_unchanged=len(sdk(SRC)),archive=str(archive.relative_to(ROOT)),archive_sha256=sha(archive),archive_bytes=archive.stat().st_size,tar=str(tar.relative_to(ROOT)),tar_sha256=sha(tar),tar_bytes=tar.stat().st_size,pdf='output/pdf/ptr-v38-submission.pdf',pdf_sha256=sha(ROOT/'output/pdf/ptr-v38-submission.pdf'),source_sha256=expected,formal_run_authorization='User requested one formal run after validated progress; explicit preference assistant submits after browser reconnection.',formal_runs_started=0,real_paid_sampling_calls=s['qwen']['actual_sampling_requests'],rejected_floor_not_deployed=True,limitations=s['limitations'])
(OUT/'delivery.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='source_sha256'},indent=2))
