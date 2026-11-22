from common import *
import subprocess
docker='/Applications/Docker.app/Contents/Resources/bin/docker';name='ptr-harness:prototypes-v26-sdk104'
identity=json.loads(subprocess.check_output([docker,'image','inspect',name],text=True))[0]
expected={str(p.relative_to(PKG)):sha(p) for p in PKG.rglob('*.py') if '__pycache__' not in p.parts and not p.name.startswith('test_') and p.name!='verify_image.py'}
script="import hashlib,json;from pathlib import Path;p=Path('/app');print(json.dumps({str(q.relative_to(p)):hashlib.sha256(q.read_bytes()).hexdigest() for q in p.rglob('*.py') if '__pycache__' not in q.parts and not q.name.startswith('test_')}))"
actual=json.loads(subprocess.check_output([docker,'run','--rm','--platform','linux/amd64','--network','none','--read-only','--entrypoint','python3',name,'-c',script],text=True))
for path in list(actual):
    if path.startswith('official-sdk/build/lib/'):
        assert actual[path]==expected[path.replace('official-sdk/build/lib/','official-sdk/')]
        del actual[path]
if actual!=expected:
    print('missing',sorted(set(expected)-set(actual)))
    print('extra',sorted(set(actual)-set(expected)))
    print('different',sorted(k for k in set(actual)&set(expected) if actual[k]!=expected[k]))
    raise ValueError('Image inventory differs')
prior=read(OUT/'linux-verification.json');assert prior['passed']
result=dict(passed=True,image=name,image_id=identity['Id'],tested_image_id=prior['image_id'],python_source_sha256=expected,
            all_python_sources_match=True,final_rebuild_changes='Image code must match final checked sources; test fixtures excluded by Dockerignore.',
            platform_submitted=False,archive_sha256=sha(ROOT/'artifacts/ptr-harness-prototypes-v26-sdk104.tar'))
save(OUT/'final-image-verification.json',result)
print('Final image code and archive verified',len(expected),'Python files')
