from common import *
from zipfile import ZipFile,ZIP_DEFLATED
from pathlib import PurePosixPath
import tarfile

sel=read(OUT/'submission-selection.json');final=read(OUT/'final-image-verification.json');assert final['passed'];dest=ROOT/'outputs/prototypes-v26-20261122';dest.mkdir(exist_ok=True)
screens={}
for key in ['B-additive','B-joint-screen','B-inverse','C-anonymous-continuation','C-anonymous-conservative','C-health-continuation']:
 p=OUT/key/'comparison.json'
 if p.exists():
  d=read(p);screens[key]={k:v for k,v in d.items() if k in ('baseline','accepted','selected','hidden_verified')}
  if 'results' in d:screens[key]['candidates']=[{k:v for k,v in r.items() if k in ('id','config','selected')} for r in d['results']]
  if 'confirmation' in d:screens[key]['confirmation']=[dict(seed=r['seed'],passed=r['passed'],selected=r['training']['selected']) for r in d['confirmation']]
save(OUT/'excluded-research-summary.json',screens)
files=set()
for parent in [PKG,ROOT/'training/prototypes_v26_20261122']:
 for p in parent.rglob('*'):
  if p.is_file() and '__pycache__' not in p.parts and p.suffix not in ('.pyc','.npz','.joblib','.tar','.zip') and p.name!='.DS_Store':files.add(p)
for name in ['submission-selection.json','excluded-research-summary.json','linux-verification.json','final-image-verification.json','unit-tests.log','build.log','linux-verification.log']:
 files.add(OUT/name)
for name in ['A-bank-continuation','B-spectral-continuation']:
 for n in ['protocol.json','comparison.json']:files.add(OUT/name/n)
 for p in (OUT/name).glob('*/training.json'):files.add(p)
for n in ['protocol.json','comparison.json']:files.add(ROOT/'output/compensation_v25_20261122/C-conservative'/n)
files.add(ROOT/'output/pdf/ptr-v26-submission.pdf')
# Publication contains code and measurement records, not datasets or weights.
manifest=dict(version='v26',date='2026-11-22',source_repository='resplendent-ct/ptr',files=[dict(path=str(p.relative_to(ROOT)),sha256=sha(p),git_blob_sha1=hashlib.sha1(b'blob '+str(p.stat().st_size).encode()+b'\0'+p.read_bytes()).hexdigest(),bytes=p.stat().st_size) for p in sorted(files)],selected=sel['selected'],image=final['image'],image_sha256=final['archive_sha256'],platform_trials_started=0)
save(OUT/'publication-manifest.json',manifest);files.add(OUT/'publication-manifest.json')
archive=dest/'v26-source-and-results.zip'
with ZipFile(archive,'w',compression=ZIP_DEFLATED,compresslevel=6,strict_timestamps=False) as z:
 for p in sorted(files):z.write(p,str(p.relative_to(ROOT)))
with ZipFile(archive) as z:
 assert z.testzip() is None
 for row in manifest['files']:assert hashlib.sha256(z.read(row['path'])).hexdigest()==row['sha256']
image=ROOT/'artifacts/ptr-harness-prototypes-v26-sdk104.tar';blob_count=0
with tarfile.open(image) as tar:
 for member in tar:
  name=PurePosixPath(member.name)
  if member.isfile() and len(name.parts)==3 and name.parts[:2]==('blobs','sha256'):
   h=hashlib.sha256();stream=tar.extractfile(member)
   for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
   assert h.hexdigest()==name.name;blob_count+=1
assert blob_count>0
for key,row in sel['selected'].items():
 folder=dest/('selected-'+key)
 if not folder.exists():app.package_candidate(key,ROOT/row['selected_checkpoint'],folder)
 assert sha(folder/'checkpoint.npz')==row['sha256']
save(dest/'delivery.json',dict(version='v26',source_archive=str(archive.relative_to(ROOT)),source_archive_sha256=sha(archive),files=len(files),image_archive=str(image.relative_to(ROOT)),image_sha256=sha(image),image_blobs_verified=blob_count,report='output/pdf/ptr-v26-submission.pdf',report_sha256=sha(ROOT/'output/pdf/ptr-v26-submission.pdf'),local_checks_passed=True,platform_trials_started=0,selected=sel['selected']))
print(dict(files=len(files),source_archive=str(archive),image_blobs=blob_count))
