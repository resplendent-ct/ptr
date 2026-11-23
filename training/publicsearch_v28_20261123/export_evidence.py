"""Create a source/metrics-only review bundle; never export datasets or weights."""
import argparse,hashlib,json,shutil,csv
from pathlib import Path

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def main():
    p=argparse.ArgumentParser();p.add_argument('--workspace',type=Path,required=True);a=p.parse_args();root=a.workspace.resolve()
    repo=Path(__file__).resolve().parents[2];source=root/'runs/harness/a-generalization-v28';target=repo/'research/windows-generalization-v28'
    target.mkdir(parents=True,exist_ok=True)
    def clean(v):
        if isinstance(v,dict):return {k:clean(x) for k,x in v.items()}
        if isinstance(v,list):return [clean(x) for x in v]
        if isinstance(v,str):return v.replace(str(root),'WORKSPACE').replace(root.as_posix(),'WORKSPACE')
        return v
    manifest=[];rows=[];cloud=[]
    files=list(source.glob('*.json'))
    for key in 'ABC':
        files+=list((source/key).glob('*.json'))
        for f in sorted((source/key).glob('*/result.json')):
            files.append(f);r=read(f)
            rows.append(dict(task=key,trial=r['name'],seed=r['seed'],epochs=r['epochs'],best_epoch=r['best_epoch'],
                             parent=r['parent'],selected=r['selected'],wall_seconds=r['wall_seconds'],
                             checkpoint_sha256=r['selected_sha256'],reload_verified=r['reload_and_order_verified']))
            receipt=f.parent/'tracking/swanlab-submission.json'
            if receipt.exists():
                q=read(receipt);cloud.append(dict(task=key,trial=r['name'],status=q['status'],url=q.get('url'),
                    metric_count=q.get('verified_metric_count'),points=q.get('verified_points'),profile=q.get('profile')))
                files.append(receipt)
    for f in files:
        relative=f.relative_to(source);dest=target/'evidence'/relative;dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_text(json.dumps(clean(read(f)),ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf-8')
        manifest.append(dict(path=dest.relative_to(target).as_posix(),sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),bytes=dest.stat().st_size))
    for f in source.glob('*tests.log'):
        dest=target/f.name;shutil.copyfile(f,dest)
    summary=dict(completed_trials=len(rows),epochs=sum(r['epochs'] for r in rows),rows=rows,cloud=cloud,
                 cloud_verified=sum(q['status']=='VERIFIED' for q in cloud),qwen=read(source/'qwen-status.json'),
                 hidden_test_verified=False,production_registry_promoted=False,
                 limitations=['Historically reused source-domain validation and Batch10 are not independent hidden evidence',
                              'Confirmation seeds vary inherited optimizer ordering, not every deterministic source expert',
                              'The FLAML comparison covers three frozen categorical mechanisms; it does not prove planner superiority',
                              'One Qwen request failed with unknown usage; no usable Qwen advice was received; reservations retained'])
    (target/'summary.json').write_text(json.dumps(clean(summary),ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf-8')
    (target/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    print('EXPORTED',len(manifest),'files;',len(rows),'trials;',summary['epochs'],'epochs;',summary['cloud_verified'],'cloud verified')

if __name__=='__main__':main()
