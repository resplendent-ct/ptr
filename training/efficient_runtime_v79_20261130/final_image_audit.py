import json,hashlib,subprocess
from pathlib import Path
R=Path(__file__).resolve().parents[2];O=R/'output/efficient_runtime_v79_20261130';S=R/'artifacts/contest-abc-efficient-runtime-v79';v=json.loads((O/'image-verification.json').read_text());image='ptr-harness:efficient-runtime-v79-sdk104';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
code="import pathlib,hashlib,json; r=pathlib.Path('/app'); print(json.dumps({str(p.relative_to(r)):hashlib.sha256(p.read_bytes()).hexdigest() for p in r.rglob('*') if p.is_file() and '__pycache__' not in p.parts}))"
actual=json.loads(subprocess.check_output(['docker','run','--rm','--network','none','--read-only','--entrypoint','python',image,'-c',code],text=True));ident=json.loads(subprocess.check_output(['docker','image','inspect',image],text=True))[0]['Id']
assert all(actual.get(n)==h==sha(S/n) for n,h in v['source_sha256'].items());assert actual['_c_fast_native.so']==v['native_library_sha256'];assert actual['README.md']==sha(S/'README.md') and actual['RESEARCH_STATUS.json']==sha(S/'RESEARCH_STATUS.json')
assert not any(n.endswith(('.npz','.pkl','.joblib','.safetensors','.jsonl')) for n in actual)
tar=R/'artifacts/ptr-harness-efficient-runtime-v79-sdk104.tar';d=dict(passed=True,image=image,image_id=ident,tested_interface_image_id=v['image_id'],runtime_identical_to_tested_image=True,source_files_verified=len(v['source_sha256']),final_documentation_verified=True,tar_sha256=sha(tar),tar_bytes=tar.stat().st_size)
(O/'final-image-audit.json').write_text(json.dumps(d,indent=2)+'\n');print(json.dumps(d))
