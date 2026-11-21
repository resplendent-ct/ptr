"""User-authorized local research evaluation; no platform permission asserted.

Batch 3-6 is a fixed temporal validation split; Batch 7-10 remains logically
sealed by archive/member manifest and is never decompressed by this script.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
import hashlib,json,sys
from pathlib import Path
from zipfile import ZipFile
from datetime import datetime,timezone
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'output/A_batch_audit_20261121/local-validation'
DATA=ROOT/'data/local-temporal-validation-20261121'
RAW=ROOT/'data/raw/gas/source.zip'
PKG=ROOT/'artifacts/contest-abc-fusion-v17'
sys.path[:0]=[str(PKG),str(PKG/'official-sdk')]
import contest_submission as app
MODELS={
    'official_baseline':'cpu-a-guide-20261110-v1/checkpoint.npz',
    'current_v17':'output/continuation_fusion_v17_20261121/jobs/A-fusion-anchor-lr2e-05-seed42/last.npz',
}
CLASSES=['Ethanol','Ethylene','Ammonia','Acetaldehyde','Acetone','Toluene']
COUNTS={3:1586,4:161,5:197,6:2300,7:3613,8:294,9:470,10:3600}

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def save(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    app.write_json(p,v)
def runtime():return {str(p.relative_to(PKG)):sha(p) for p in sorted(PKG.rglob('*.py')) if not p.name.startswith('test_') and '__pycache__' not in p.parts}
def fingerprint(values):
    x=np.asarray(values,dtype='<f8').copy();x[x==0]=0.
    return hashlib.sha256(x.tobytes()).hexdigest()


def freeze():
    if (OUT/'protocol.json').exists():raise FileExistsError('Already frozen')
    assert sha(RAW)=='91e8f466f202e7a093d657673ce47311c3e90416f7df3057966058961c351fe4'
    # Central-directory metadata only: no held-out member contents are read.
    with ZipFile(RAW) as z:
        members={str(b):dict(member=f'Dataset/batch{b}.dat',rows=COUNTS[b],
            crc32=z.getinfo(f'Dataset/batch{b}.dat').CRC,bytes=z.getinfo(f'Dataset/batch{b}.dat').file_size) for b in range(3,11)}
    save(OUT/'protocol.json',dict(frozen_at=datetime.now(timezone.utc).isoformat(),
        user_authorization='那可以将Batch 3-10用于本地评测',scope='local_research_only',platform_permission_confirmed=False,
        validation_batches=[3,4,5,6],sealed_test_batches=[7,8,9,10],archive_sha256=sha(RAW),members=members,
        known_public={s:sha(ROOT/f'cpu-a-guide-20261110-v1/public/{s}.jsonl') for s in ('train','validation')},
        models={k:dict(path=v,sha256=sha(ROOT/v)) for k,v in MODELS.items()},runtime=runtime(),driver_sha256=sha(Path(__file__)),
        primary_metric='macro_f1_fixed_six_classes',secondary_metric='accuracy',
        metric_policy='Zero-division gives 0 for unsupported classes in fixed-six-class Macro-F1; also report present-label Macro-F1 separately. Pooled metrics and equal-batch mean are distinct.',
        duplicate_policy='Before any prediction, exclude validation rows whose exact float64 features match authorized Batch 1/2; ignore labels when checking. Keep within-new-validation repeats and report counts.',
        model_selection=False,gradient_updates=False,statistic_fitting=False,one_shot=True,
        sealed_test_policy='Archive SHA-256 plus member names/counts is a logical seal, not encryption or an OS access barrier. Do not decompress, score, or expose Batch 7-10.',
        qwen_plan='After successful schema/evaluation checks, make exactly one request to the previously bound Qwen sampler to reproduce the frozen v17 source-only experiment. No automatic sampling retry.',
        platform_submitted=False))


def prepare():
    p=read(OUT/'protocol.json')
    assert sha(RAW)==p['archive_sha256'] and sha(Path(__file__))==p['driver_sha256']
    if DATA.exists():raise FileExistsError(DATA)
    known=set()
    for split in ('train','validation'):
        file=ROOT/f'cpu-a-guide-20261110-v1/public/{split}.jsonl';assert sha(file)==p['known_public'][split]
        for line in file.read_text().splitlines():
            if line.strip():known.add(fingerprint(json.loads(line)['inputs']['features']))
    rows=[];excluded=[];new_hashes=[];batch_counts={}
    with ZipFile(RAW) as z:
        for b in p['validation_batches']:
            lines=z.read(p['members'][str(b)]['member']).decode().splitlines()
            assert len(lines)==COUNTS[b]
            kept=0
            for index,line in enumerate(lines,1):
                parts=line.split();assert len(parts)==129
                label=int(parts[0]);assert 1<=label<=6
                pairs=[item.split(':') for item in parts[1:]]
                assert [int(k) for k,v in pairs]==list(range(1,129))
                values=[float(v) for k,v in pairs];assert np.isfinite(values).all()
                identity=f'local-uci224-b{b:02d}-r{index:05d}';digest=fingerprint(values)
                if digest in known:
                    excluded.append(dict(id=identity,feature_sha256=digest));continue
                rows.append(dict(id=identity,inputs=dict(features=values),answer=CLASSES[label-1],meta=dict(source_batch=b,source_index=index,scope='local_research_only')))
                new_hashes.append(digest);kept+=1
            batch_counts[str(b)]=dict(raw=len(lines),included=kept,excluded=len(lines)-kept)
    DATA.mkdir(parents=True)
    dest=DATA/'validation.jsonl'
    dest.write_text(''.join(json.dumps(r,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n' for r in rows))
    save(DATA/'manifest.json',dict(rows=len(rows),validation_sha256=sha(dest),archive_sha256=sha(RAW),batch_counts=batch_counts,
        excluded_exact_public_matches=excluded,repeated_feature_rows_within_validation=len(new_hashes)-len(set(new_hashes)),
        sample_ids=[r['id'] for r in rows],platform_permission_confirmed=False))
    save(OUT/'data-verification.json',{k:v for k,v in read(DATA/'manifest.json').items() if k not in ('sample_ids',)})
    save(OUT/'sealed-test-manifest.json',dict(archive_sha256=p['archive_sha256'],members={k:v for k,v in p['members'].items() if int(k) in p['sealed_test_batches']},rows=sum(COUNTS[b] for b in p['sealed_test_batches']),member_contents_opened=False,predictions_generated=False,labels_scored=False))
    print('PREPARED',len(rows),'excluded',len(excluded),flush=True)


def metrics(y,p):
    matrix=np.zeros((6,6),dtype=np.int64)
    np.add.at(matrix,(y,p),1)
    tp=np.diag(matrix).astype(float);support=matrix.sum(1);predicted=matrix.sum(0)
    f1=np.divide(2*tp,support+predicted,out=np.zeros(6),where=support+predicted>0)
    precision=np.divide(tp,predicted,out=np.zeros(6),where=predicted>0)
    recall=np.divide(tp,support,out=np.zeros(6),where=support>0)
    return dict(rows=len(y),accuracy=float(np.mean(y==p)),macro_f1=float(f1.mean()),
        macro_f1_present_labels=float(f1[support>0].mean()),confusion_matrix=matrix.tolist(),
        per_class={name:dict(support=int(support[i]),predicted=int(predicted[i]),precision=float(precision[i]),recall=float(recall[i]),f1=float(f1[i])) for i,name in enumerate(CLASSES)})


def evaluate():
    dest=OUT/'evaluation.json'
    if dest.exists() or (OUT/'evaluation-started.json').exists():raise RuntimeError('One-shot already attempted; inspect receipt')
    protocol=read(OUT/'protocol.json');manifest=read(DATA/'manifest.json')
    assert sha(DATA/'validation.jsonl')==manifest['validation_sha256'] and runtime()==protocol['runtime']
    data=[json.loads(line) for line in (DATA/'validation.jsonl').read_text().splitlines()]
    batches=np.asarray([r['meta']['source_batch'] for r in data]);results={}
    save(OUT/'evaluation-started.json',dict(started_at=datetime.now(timezone.utc).isoformat(),model_names=list(protocol['models']),validation_sha256=manifest['validation_sha256']))
    for name,entry in protocol['models'].items():
        cp=ROOT/entry['path'];assert sha(cp)==entry['sha256']
        model=app.backend('A').load(cp);d=app.rows_data(data,model)
        assert d['x'].shape==(len(data),128) and model.meta['classes']==CLASSES
        score=np.concatenate([model.predict(d['x'][i:i+128]) for i in range(0,len(data),128)])
        assert score.shape==(len(data),6) and np.isfinite(score).all() and np.all(score>=0) and np.allclose(score.sum(1),1.)
        pred=score.argmax(1)
        by_batch={str(b):metrics(d['y'][batches==b],pred[batches==b]) for b in protocol['validation_batches']}
        results[name]=dict(checkpoint=entry,pooled=metrics(d['y'],pred),by_batch=by_batch,
            equal_batch_mean={k:float(np.mean([m[k] for m in by_batch.values()])) for k in ('macro_f1','accuracy')})
        np.savez_compressed(OUT/(name+'-predictions.npz'),probabilities=score,predicted=pred,sample_id=np.asarray([r['id'] for r in data]))
        assert sha(cp)==entry['sha256']
    save(dest,dict(completed_at=datetime.now(timezone.utc).isoformat(),scope='local_temporal_validation',validation_batches=protocol['validation_batches'],
        rows=len(data),results=results,checkpoint_unchanged=True,all_schema_checks_passed=True,source_or_development_overlap_removed=True,
        sealed_test_evaluated=False,platform_permission_confirmed=False,platform_submitted=False,qwen_calls_at_evaluation=0))
    print(json.dumps({k:dict(pooled=v['pooled'],equal_batch_mean=v['equal_batch_mean']) for k,v in results.items()},ensure_ascii=False,indent=2))


if __name__=='__main__':{'freeze':freeze,'prepare':prepare,'evaluate':evaluate}[sys.argv[1]]()
