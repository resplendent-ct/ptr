"""Export explicitly experimental image and source/research evidence locally. Never uploads."""
from pathlib import Path
import json,subprocess,hashlib,zipfile
R=Path(__file__).resolve().parents[2];O=R/'output/a_prototypes_v56_20261128';S=R/'artifacts/contest-abc-a-residual-v56';D='/Applications/Docker.app/Contents/Resources/bin/docker';I='ptr-harness:a-residual-v56-sdk104'
q=json.loads((O/'qualification.json').read_text());assert all(x['passed'] for x in q['verification'].values());assert q['status']=='EXPERIMENTAL_NOT_PROMOTED' and not q['local_performance_gate_passed']
identity=json.loads(subprocess.check_output([D,'image','inspect',I],text=True))[0];assert identity['Id']==q['image_verification']['image_id'] and identity['Os']=='linux' and identity['Architecture']=='amd64'
subprocess.run([D,'run','--rm','--platform','linux/amd64','--network','none','--read-only',I,'describe'],check=True)
tar=R/'artifacts/ptr-harness-a-residual-v56-sdk104.tar';subprocess.run([D,'save','-o',str(tar),I],check=True)
archive=R/'artifacts/ptr-a-residual-v56-source.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
 for p in sorted(S.rglob('*')):
  if not p.is_file() or '__pycache__' in p.parts or p.suffix in ('.pyc','.so','.zip','.tar') or p.name=='.DS_Store':continue
  assert p.suffix not in ('.npz','.npy','.pkl','.joblib','.safetensors','.jsonl'),p
  z.write(p,'contest-abc-a-residual-v56/'+str(p.relative_to(S)))
 z.write(R/'docs/v56-A继续优化与BC锁定.md','contest-abc-a-residual-v56/LOCAL_VALIDATION_zh.md')
 z.write(O/'qualification.json','contest-abc-a-residual-v56/LOCAL_VALIDATION.json')
with zipfile.ZipFile(archive) as z:assert z.testzip() is None
research=R/'artifacts/ptr-a-v56-research.zip'
with zipfile.ZipFile(research,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
 for base in [R/'training/a_prototypes_v56_20261128',O]:
  for p in sorted(base.rglob('*')):
   if not p.is_file() or '__pycache__' in p.parts or p.suffix not in ('.py','.log','.json'):continue
   if base==O and any(t in ('candidate','saved-state','workspace') or t.startswith('isolated-portable') for t in p.parts):continue
   z.write(p,str(p.relative_to(R)))
with zipfile.ZipFile(research) as z:assert z.testzip() is None
def record(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for part in iter(lambda:f.read(1024*1024),b''):h.update(part)
 return dict(path=str(p.relative_to(R)),bytes=p.stat().st_size,sha256=h.hexdigest())
result=dict(status='EXPERIMENTAL_NOT_PROMOTED',recommended_release='conditional-recovery-v55',local_performance_gate_passed=False,image=I,image_id=identity['Id'],archive=record(tar),source_archive=record(archive),research_archive=record(research),platform_submitted=False,paid_model_calls=0,platform_target_met=None)
(O/'release.json').write_text(json.dumps(result,indent=2)+'\n');q['release']=result;(O/'qualification.json').write_text(json.dumps(q,indent=2)+'\n');print(json.dumps(result,indent=2))
