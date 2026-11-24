"""Publish the reviewed v31 source snapshot to the existing private repository."""
import base64
import hashlib
import json
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'output/localgain_v31_20261124'
SOURCE=ROOT/'artifacts/contest-abc-localgain-v31'
GH='/opt/homebrew/bin/gh'
REPO='resplendent-ct/ptr'
TX=OUT/'github-transaction'
TX.mkdir(exist_ok=True)


def read(path):return json.loads(path.read_text())
def save(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def blobsha(data):return hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
def api(endpoint,method='GET',value=None):
    args=[GH,'api',endpoint,'--method',method]
    if value is not None:
        request=TX/'request.json';save(request,value);args+=['--input',str(request)]
    return json.loads(subprocess.check_output(args,text=True))


def main():
    assert read(OUT/'linux-verification.json')['passed']
    assert read(OUT/'archive-verification.json')['passed']
    assert read(OUT/'pdf-verification.json')['visually_verified']
    for name,h in read(OUT/'image-source-hashes.json').items():assert sha(SOURCE/name)==h
    receipt_path=OUT/'github-receipt.json'
    if receipt_path.exists():
        print(json.dumps(read(receipt_path),ensure_ascii=False));return
    if (TX/'pending-commit.json').exists():raise RuntimeError('Pending publication exists; inspect remote state before retrying')
    files=[ROOT/name for name in read(OUT/'publication-files.json')]
    rows=[]
    for path in sorted(set(files)):
        relative=path.relative_to(ROOT).as_posix();data=path.read_bytes()
        assert path.suffix not in ('.npz','.tar','.zip','.npy','.joblib') and '.env' not in path.name
        if path.suffix!='.pdf':data.decode('utf-8')
        rows.append(dict(path=relative,sha256=sha(path),git_blob_sha1=blobsha(data)))
    manifest=OUT/'publication-manifest.json'
    save(manifest,dict(source_version='v31',files=rows,raw_datasets=False,research_checkpoints=False,credentials=False))
    rows.append(dict(path=manifest.relative_to(ROOT).as_posix(),sha256=sha(manifest),git_blob_sha1=blobsha(manifest.read_bytes())))
    repo=api('repos/'+REPO);assert repo['private'] and repo['default_branch']=='main'
    base=api('repos/'+REPO+'/git/ref/heads/main')['object']['sha']
    base_tree=api('repos/'+REPO+'/git/commits/'+base)['tree']['sha']
    original=api('repos/'+REPO+'/git/trees/'+base_tree+'?recursive=1');assert not original.get('truncated')
    existing={r['path']:r for r in original['tree']}
    for row in rows:
        if row['path'] in existing:assert existing[row['path']]['sha']==row['git_blob_sha1'],'Conflicting published file: '+row['path']
    tree=[]
    for row in rows:
        path=ROOT/row['path'];data=path.read_bytes();assert sha(path)==row['sha256']
        entry=dict(path=row['path'],mode='100755' if path.name=='build-image.sh' else '100644',type='blob')
        if path.suffix=='.pdf':
            blob=api('repos/'+REPO+'/git/blobs','POST',dict(content=base64.b64encode(data).decode(),encoding='base64'))
            assert blob['sha']==row['git_blob_sha1'];entry['sha']=blob['sha']
        else:entry['content']=data.decode('utf-8')
        tree.append(entry)
    created=api('repos/'+REPO+'/git/trees','POST',dict(base_tree=base_tree,tree=tree))
    checked=api('repos/'+REPO+'/git/trees/'+created['sha']+'?recursive=1');assert not checked.get('truncated')
    index={r['path']:r for r in checked['tree']}
    for row in rows:assert index[row['path']]['sha']==row['git_blob_sha1']
    commit=api('repos/'+REPO+'/git/commits','POST',dict(message='Add verified v31 local gains and adaptive experiment policy',tree=created['sha'],parents=[base]))
    save(TX/'pending-commit.json',dict(base=base,commit=commit['sha'],tree=created['sha']))
    assert api('repos/'+REPO+'/git/ref/heads/main')['object']['sha']==base,'Branch advanced; rebase publication before updating'
    branch='codex/localgain-v31-submission'
    api('repos/'+REPO+'/git/refs','POST',dict(ref='refs/heads/'+branch,sha=commit['sha']))
    assert api('repos/'+REPO+'/git/ref/heads/'+branch)['object']['sha']==commit['sha']
    pr=api('repos/'+REPO+'/pulls','POST',dict(title='Add v31 local A/B gains, C acceleration and adaptive experiment feedback',head=branch,base='main',draft=True,body=(Path(__file__).parent/'pr-body.md').read_text()))
    receipt=dict(repository=REPO,private=True,branch=branch,pull_request_url=pr['html_url'],draft=True,main_unchanged=True,commit=commit['sha'],source_url=f'https://github.com/{REPO}/tree/'+commit['sha']+'/artifacts/contest-abc-localgain-v31',
                 report_url=f'https://github.com/{REPO}/blob/'+commit['sha']+'/output/pdf/ptr-v31-submission.pdf',files_verified=len(rows),remote_tree_matches=True,
                 raw_datasets_uploaded=False,research_checkpoints_uploaded=False,credentials_uploaded=False)
    save(receipt_path,receipt);print(json.dumps(receipt,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
