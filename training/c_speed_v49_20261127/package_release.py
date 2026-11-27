"""Rebuild documentation-only metadata, verify identical executable content, export."""
import hashlib,json,subprocess
from pathlib import Path
R=Path(__file__).resolve().parents[2];O=R/'output/c_speed_v49_20261127';S=R/'artifacts/contest-abc-c-speed-v49';D='/Applications/Docker.app/Contents/Resources/bin/docker';I='ptr-harness:c-speed-v49-sdk104';tar=R/'artifacts/ptr-harness-c-speed-v49-sdk104.tar'
code="import pathlib,hashlib,json;root=pathlib.Path('/app');print(json.dumps({str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc'}))"
def files():return json.loads(subprocess.check_output([D,'run','--rm','--platform','linux/amd64','--network','none','--read-only','--entrypoint','python',I,'-c',code],text=True))
old=files();before=json.loads(subprocess.check_output([D,'image','inspect',I],text=True))[0]['Id']
subprocess.run([D,'build','--load','--platform','linux/amd64','-t',I,'.'],cwd=S,check=True)
new=files();changes={k for k in set(old)|set(new) if old.get(k)!=new.get(k)};assert changes=={'README.md','RESEARCH_STATUS.json'},changes
identity=json.loads(subprocess.check_output([D,'image','inspect',I],text=True))[0];assert identity['Os']=='linux' and identity['Architecture']=='amd64'
subprocess.run([D,'run','--rm','--platform','linux/amd64','--network','none','--read-only',I,'describe'],check=True)
subprocess.run([D,'save','-o',str(tar),I],check=True)
sha=hashlib.sha256()
with tar.open('rb') as f:
 for chunk in iter(lambda:f.read(1024*1024),b''):sha.update(chunk)
result=dict(image=I,validated_image_id=before,release_image_id=identity['Id'],only_documentation_changed=sorted(changes),executable_sources_and_compiled_library_identical=True,archive=str(tar.relative_to(R)),bytes=tar.stat().st_size,sha256=sha.hexdigest(),platform_submitted=False)
(O/'release.json').write_text(json.dumps(result,indent=2)+'\n')
q=json.loads((O/'qualification.json').read_text());q['release']=result;(O/'qualification.json').write_text(json.dumps(q,indent=2)+'\n')
print(json.dumps(result,indent=2))
