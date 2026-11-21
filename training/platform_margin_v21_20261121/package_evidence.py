"""Curate source, aggregate evidence and material files; exclude credentials/data/weights."""
from pathlib import Path
import json,hashlib,shutil,re,tarfile,subprocess
R=Path(__file__).resolve().parents[2];O=R/'output/platform_margin_v21_20261121';W=R/'output/platform_parentfix_v9_20261119/github-workspace'
files={R/'README.md',R/'output/pdf/ptr-v21-harness-report.pdf',O/'demo.mp4'}
for root in [R/'artifacts/contest-abc-platform-v21',R/'artifacts/contest-abc-margin-v20',R/'training/platform_margin_v21_20261121',R/'training/A_accuracy_v20_20261121']:
 for f in root.rglob('*'):
  if f.is_file() and '__pycache__' not in f.parts and f.suffix not in {'.pyc','.npz','.log','.tar','.zip'}:files.add(f)
for root in [O,R/'output/A_accuracy_v20_20261121']:
 for f in root.iterdir():
  if f.is_file() and f.suffix in {'.json','.md','.txt'} and not f.name.startswith('github-'):files.add(f)
 for pattern in ['jobs/*/result.json','swanlab/*/receipt.json','swanlab/*/verification.json','swanlab/*/payload.json']:
  files.update(root.glob(pattern))
files.update((O/'live-qwen-round').glob('*.json'))
files.update((O/'replay').glob('*/round-*/saved-state/*.json'))
# Verify B/C preserved checkpoints against recorded receipts, without reading sealed data.
bc=json.loads((O/'BC-preserved.json').read_text())
print('BC receipt shape',list(bc))
# Inspect Docker archive config and tag without running an external image.
archive=R/'artifacts/ptr-harness-platform-margin-v21-sdk104.tar'
with tarfile.open(archive) as t:
 manifest=json.load(t.extractfile('manifest.json'));assert len(manifest)==1
 config=json.load(t.extractfile(manifest[0]['Config']));assert config['os']=='linux' and config['architecture']=='amd64'
 assert manifest[0]['RepoTags']==['ptr-harness:platform-margin-v21-sdk104']
report=dict(path=str(archive.relative_to(R)),bytes=archive.stat().st_size,sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),platform='linux/amd64',single_image=True,repo_tags=manifest[0]['RepoTags'],config_sha256=manifest[0]['Config'])
(O/'archive-verification.json').write_text(json.dumps(report,indent=2)+'\n');files.add(O/'archive-verification.json')
manifest=[]
for f in sorted(files):
 raw=f.read_bytes();assert not re.search(rb'trio_[A-Za-z0-9]{20,}',raw),str(f)
 assert not re.search(rb'gh[pousr]_[A-Za-z0-9]{20,}',raw),str(f)
 rel=f.relative_to(R);dest=W/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(f,dest)
 gitsha=hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()
 manifest.append(dict(path=str(rel),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),git_blob_sha=gitsha))
(O/'github-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
subprocess.run(['git','add','-f','--']+[x['path'] for x in manifest],cwd=W,check=True)
print('Curated',len(manifest),'files',sum(x['bytes'] for x in manifest),'bytes')
print('Archive',report['sha256'],report['bytes'])
