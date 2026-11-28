"""Package verified source and reports; never package data, checkpoints or secrets."""
from pathlib import Path
import json,hashlib,zipfile,tarfile
R=Path(__file__).resolve().parents[2];O=R/'output/a_path_v57_20261128';S=R/'artifacts/contest-abc-a-path-v57'
q=json.loads((O/'qualification.json').read_text());v=json.loads((O/'image-verification.json').read_text())
assert q['status']=='LOCAL_FULL_PATH_VERIFIED_PLATFORM_UNVERIFIED' and v['passed']
tar=R/'artifacts/ptr-harness-a-path-v57-sdk104.tar'
with tarfile.open(tar) as t:
    m=json.load(t.extractfile('manifest.json'));assert len(m)==1
    assert 'ptr-harness:a-path-v57-sdk104' in m[0]['RepoTags']
    index=json.load(t.extractfile('index.json'));assert index['manifests'][0]['digest']==v['image_id']
    # Docker's image ID here is the OCI index digest, not its config digest.
    blob=t.extractfile('blobs/sha256/'+v['image_id'].split(':')[1]).read()
    assert 'sha256:'+hashlib.sha256(blob).hexdigest()==v['image_id']
paths=[]
for p in sorted(S.rglob('*')):
    if not p.is_file() or '__pycache__' in p.parts or p.suffix in ('.pyc','.so','.zip','.tar') or p.name=='.DS_Store':continue
    assert p.suffix not in ('.npz','.npy','.pkl','.joblib','.safetensors','.jsonl');paths.append(p)
paths += [R/'docs/v57-A完整执行路径修复.md']
paths += sorted((R/'training/a_path_v57_20261128').glob('*.py'))
for name in ['qualification.json','confirmation-protocol.json','initial-verification.json','development-comparison.json',
             'image-verification.json','changed-files.json','native-tests.log','linux-tests.log','path-tests.log','policy-tests.log']:
    paths.append(O/name)
for name in ['candidate-787639-recorded','baseline-787639-recorded','candidate-linux-797651-recorded','baseline-linux-797651-recorded']:
    paths.extend([O/name/'report.json',O/name/'protocol.json'])
archive=R/'artifacts/ptr-a-path-v57-source.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
    for p in paths:z.write(p,str(p.relative_to(R)))
with zipfile.ZipFile(archive) as z:assert z.testzip() is None
research=R/'artifacts/ptr-a-path-v57-research.zip'
with zipfile.ZipFile(research,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
    for p in paths:
        if not p.is_relative_to(S):z.write(p,str(p.relative_to(R)))
    for p in sorted(O.glob('*.log')):
        if p not in paths:z.write(p,str(p.relative_to(R)))
with zipfile.ZipFile(research) as z:assert z.testzip() is None
def rec(p):return dict(path=str(p.relative_to(R)),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
release=dict(status=q['status'],image='ptr-harness:a-path-v57-sdk104',image_id=v['image_id'],archive=rec(tar),
    source_archive=rec(archive),research_archive=rec(research),platform_submitted=False,formal_runs_started=0)
(O/'release.json').write_text(json.dumps(release,indent=2)+'\n');paths.append(O/'release.json')
(O/'github-tree-manifest.json').write_text(json.dumps([rec(p) for p in paths],indent=2))
print(json.dumps(dict(release=release,publication_files=len(paths)),indent=2))
