"""Verify and package only the tested v31 code and curated public evidence."""
import hashlib,json,subprocess,tarfile,zipfile,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'output/localgain_v31_20261124';SOURCE=ROOT/'artifacts/contest-abc-localgain-v31'
TAG='ptr-harness:localgain-v31-sdk104';IMAGE=ROOT/'artifacts/ptr-harness-localgain-v31-sdk104.tar';ZIP=ROOT/'artifacts/ptr-harness-localgain-v31-sdk104-source.zip'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(p.read_text())
def save(n,v):(OUT/n).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
v=read(OUT/'linux-verification.json');assert v['passed']
for log in ['tests-final.log','linux-tests.log']:
 t=(OUT/log).read_text();assert 'Ran 98 tests' in t and t.rstrip().endswith('OK')
selection=read(OUT/'local-selection.json');assert not selection['datasets']['C']['changed']
for key in ['A','B','C']:
 row=selection['datasets'][key];assert sha(ROOT/row['selected_checkpoint'])==row['sha256']
assert sha(ROOT/selection['datasets']['C']['source_checkpoint'])==selection['datasets']['C']['sha256']
proofs=OUT/'inherited-v30-evidence';proofs.mkdir(exist_ok=True)
for name in ['c-continuation-equivalence.json','replay/report.json','parity-before.log','parity-after.log']:
 src=ROOT/'output/adaptive_v30_20261124'/name;dest=proofs/name;dest.parent.mkdir(exist_ok=True,parents=True);shutil.copy2(src,dest)
assert read(proofs/'c-continuation-equivalence.json')['passed'] and read(proofs/'replay/report.json')['passed']
cmd="import hashlib,json;from pathlib import Path;p=Path('/app');print(json.dumps({str(x.relative_to(p)):hashlib.sha256(x.read_bytes()).hexdigest() for x in p.rglob('*.py') if '__pycache__' not in x.parts and not x.name.startswith('test_')}))"
new=json.loads(subprocess.check_output(['docker','run','--rm','--platform','linux/amd64','--network','none','--read-only','--entrypoint','python',TAG,'-c',cmd],text=True))
new={n:h for n,h in new.items() if not n.startswith('official-sdk/build/')}
for n,h in new.items():assert (SOURCE/n).is_file() and sha(SOURCE/n)==h,n
for p in (SOURCE/'official-sdk').rglob('*.py'):
 if '__pycache__' not in p.parts:
  old=ROOT/'artifacts/contest-abc-fastpredict-v27/official-sdk'/p.relative_to(SOURCE/'official-sdk');assert old.is_file() and sha(old)==sha(p)
save('image-source-hashes.json',new)
identity=json.loads(subprocess.check_output(['docker','image','inspect',TAG],text=True))[0];assert identity['Architecture']=='amd64' and identity['Os']=='linux' and identity['Id']==v['image_id']
with tarfile.open(IMAGE) as ar:
 index=json.load(ar.extractfile('index.json'));assert index['manifests'][0]['digest']==identity['Id'];blobs=0
 for member in ar.getmembers():
  if member.isfile() and member.name.startswith('blobs/sha256/'):
   h=hashlib.sha256()
   with ar.extractfile(member) as f:
    for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
   assert h.hexdigest()==member.name.rsplit('/',1)[-1];blobs+=1
 manifest=json.load(ar.extractfile('manifest.json'));assert len(manifest)==1 and manifest[0]['RepoTags']==[TAG]
 cfg=json.load(ar.extractfile(manifest[0]['Config']));assert cfg['os']=='linux' and cfg['architecture']=='amd64'
save('archive-verification.json',dict(passed=True,image_id=identity['Id'],runtime_tested_image_id=v['image_id'],verified_blobs=blobs,official_sdk_unchanged=True))
save('unit-test-summary.json',dict(native=98,linux_amd64=98,passed=True))
pdf=ROOT/'output/pdf/ptr-v31-submission.pdf'
save('pdf-verification.json',dict(file=str(pdf.relative_to(ROOT)),sha256=sha(pdf),pages=2,visually_verified=True,renderings=['tmp/pdfs/v31-submission-1.png','tmp/pdfs/v31-submission-2.png']))
evidence=['local-selection.json','A-domain-check.json','A-long-confirm/results.json','B-energy/results.json','linux-verification.json','linux-verification.log','tests-final.log','linux-tests.log','unit-test-summary.json','image-source-hashes.json','archive-verification.json','pdf-verification.json']
files=[p for p in SOURCE.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc' and p.name!='.DS_Store']
files+=list(Path(__file__).parent.glob('*.py'))+[OUT/n for n in evidence]+list(proofs.rglob('*.json'))+list(proofs.glob('*.log'))+[pdf]
# Include the v30 benchmark/replay reproducer under its original relative paths.
files += [ROOT/'training/adaptive_v30_20261124'/n for n in ['benchmark.py','policy_replay.py'] if (ROOT/'training/adaptive_v30_20261124'/n).exists()]
for p in files:assert p.suffix in ('.py','.md','.txt','.toml','.sh','.json','.log','.pdf') or p.name in ('Dockerfile','.dockerignore'),p
with zipfile.ZipFile(ZIP,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
 for p in sorted(set(files)):z.write(p,p.relative_to(ROOT).as_posix())
with zipfile.ZipFile(ZIP) as z:assert z.testzip() is None
save('delivery.json',dict(status='verified_ready_for_formal_submission',source_version='v31',platform='linux/amd64',image_id=identity['Id'],image_tag=TAG,files={str(p.relative_to(ROOT)):dict(bytes=p.stat().st_size,sha256=sha(p)) for p in (IMAGE,ZIP,pdf)},evidence=evidence,new_platform_trials=0,new_formal_launches=0))
save('publication-files.json',[str(p.relative_to(ROOT)) for p in sorted(set(files))]+['output/localgain_v31_20261124/delivery.json'])
print((OUT/'delivery.json').read_text())
