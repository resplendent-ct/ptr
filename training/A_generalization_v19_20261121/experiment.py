"""Source-only continuation of v17 with a source-support odds-fusion correction."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import copy,hashlib,json,math,sys,time
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'output/A_generalization_v19_20261121';PKG=ROOT/'artifacts/contest-abc-generalization-v19'
PARENT=ROOT/'output/continuation_fusion_v17_20261121/jobs/A-fusion-anchor-lr2e-05-seed42/last.npz'
sys.path[:0]=[str(PKG),str(PKG/'official-sdk')]
import contest_submission as app
import gas_pair,gas_experts,gas_support_guard as guard,fusion_training as fusion
FILES={'source':ROOT/'cpu-a-guide-20261110-v1/public/train.jsonl','old':ROOT/'cpu-a-guide-20261110-v1/public/validation.jsonl','new':ROOT/'data/local-temporal-validation-20261121/validation.jsonl'}

def read(p):return json.loads(p.read_text())
def save(p,v):p.parent.mkdir(parents=True,exist_ok=True);app.write_json(p,v)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def runtime():return {str(p.relative_to(PKG)):sha(p) for p in sorted(PKG.rglob('*.py')) if '__pycache__' not in p.parts}
def model():return app.backend('A').load(PARENT)
def data(k,m):
    rows=[json.loads(s) for s in FILES[k].read_text().splitlines() if s.strip()];b=np.asarray([r['meta']['source_batch'] for r in rows]);assert set(b)=={'source':{1},'old':{2},'new':{3,4,5,6}}[k]
    return dict(app.rows_data(rows,m),batches=b)
def score(y,p):
    c=np.zeros((6,6),int);np.add.at(c,(y,p.argmax(1)),1);tp=np.diag(c);n=c.sum(1);den=n+c.sum(0)
    f=np.divide(2.*tp,den,out=np.zeros(6),where=den>0);rec=np.divide(tp,n,out=np.zeros(6),where=n>0)
    return dict(macro_f1=float(f.mean()),accuracy=float((p.argmax(1)==y).mean()),recall=rec.tolist(),per_class_f1=f.tolist(),confusion=c.tolist(),rows=len(y))
def evaluate(m,d):
    p=m.predict(d['x']);return dict(pooled=score(d['y'],p),by_batch={str(b):score(d['y'][d['batches']==b],p[d['batches']==b]) for b in sorted(set(d['batches']))})
def freeze():
    if (OUT/'training-protocol.json').exists():raise FileExistsError('Training protocol already frozen')
    arms={'conservative':dict(cutoff_factor=.70,width=.05,shape_strength=.2),'balanced':dict(cutoff_factor=.8,width=0.,shape_strength=.2),'moderate':dict(cutoff_factor=.8,width=0.,shape_strength=.4)}
    jobs=[dict(id=f'{a}-seed{s}',arm=a,seed=s,epochs=16,learning_rate=2e-6,anchor=5.,guard=dict(spec,odds_weight=4.,evidence_cap=math.log(3.),ramp_epochs=4)) for a,spec in arms.items() for s in [42,43,44]]
    save(OUT/'training-protocol.json',dict(created_at=datetime.now(timezone.utc).isoformat(),parent_sha256=sha(PARENT),data={k:dict(path=str(v.relative_to(ROOT)),sha256=sha(v)) for k,v in FILES.items()},runtime=runtime(),driver_sha256=sha(Path(__file__)),jobs=jobs,
      trained_on='Batch1 only',development='Batch2 and Batch3-6, reused for model selection; no independent generalization claim',sealed_test_scored=False,paid_calls=0,platform_submitted=False,
      selection='Fixed seed42 representative; require all three seeds to improve new Macro-F1 and accuracy; strict version also must preserve old Macro-F1 and accuracy in all seeds. Rank arm by mean new Macro-F1. Preserve tradeoff variant separately.',
      objective='Exact guarded-mixture source cross-entropy with source deleted-label expert evidence and source leave-one-out support, plus KL to inherited raw-backbone probabilities. Original Adam moments and all parent tensors preserved. Fixed16-epoch endpoint, no target early stopping.'))
    print('FROZEN',len(jobs),'jobs',flush=True)
def train():
    proto=read(OUT/'training-protocol.json');assert sha(PARENT)==proto['parent_sha256'] and runtime()==proto['runtime'] and sha(Path(__file__))==proto['driver_sha256']
    for k,v in FILES.items():assert sha(v)==proto['data'][k]['sha256']
    parent=model();d=data('source',parent);experts=fusion.expert_evidence(parent,d['x'],d['y']);teacher=gas_pair.softmax(parent.forward(parent.normalized(d['x']))[1]);support=guard.source_support(parent,d['x'])
    before=parent.predict(d['x'])
    for job in proto['jobs']:
        folder=OUT/'jobs'/job['id']
        if (folder/'result.json').exists():continue
        folder.mkdir(parents=True,exist_ok=True);m=model();guard.initialize(m,d['x'],d['y'],job['guard']);migration=float(np.max(abs(before-m.predict(d['x']))));assert migration==0.
        for name in ('params','first','second'):
            for k,v in getattr(parent,name).items():np.testing.assert_array_equal(v,getattr(m,name)[k])
        m.meta['learning_rate']=job['learning_rate'];trace=[];started=time.monotonic()
        for epoch in range(1,job['epochs']+1):
            snap=app.epoch_snapshot(m,parent)
            loss,parts=fusion.fit_epoch(m,d['x'],d['y'],experts,training_seed=job['seed'],teacher=teacher,anchor=job['anchor'],guard_support=support)
            update=app.require_epoch_update(m,snap);delta=math.sqrt(sum(float(np.square(m.params[k]-parent.params[k]).sum()) for k in ('w1','b1','w2','b2')))
            trace.append(dict(epoch=epoch,loss=loss,components=parts,backbone_distance=delta,update=update,guard_strength=m.meta['gas_support_guard']['strength']))
        m.save(folder/'last.npz');loaded=app.backend('A').load(folder/'last.npz');np.testing.assert_array_equal(m.predict(d['x'][:32]),loaded.predict(d['x'][:32]))
        save(folder/'result.json',dict(**job,checkpoint=dict(path=str((folder/'last.npz').relative_to(ROOT)),sha256=sha(folder/'last.npz')),trace=trace,source_rows=len(d['x']),steps_added=m.meta['steps']-parent.meta['steps'],migration_max_delta=migration,optimizer_preserved=True,source_scaler_preserved=bool(np.array_equal(m.mean,parent.mean) and np.array_equal(m.scale,parent.scale)),seconds=time.monotonic()-started,development_scored=False))
        print('TRAINED',job['id'],round(time.monotonic()-started,2),'seconds',flush=True)
def assess():
    dest=OUT/'evaluation.json'
    if dest.exists():raise FileExistsError(dest)
    proto=read(OUT/'training-protocol.json');parent=model();datasets={k:data(k,parent) for k in ['old','new']};baseline={k:evaluate(parent,d) for k,d in datasets.items()};records=[];ablations={}
    for job in proto['jobs']:
        r=read(OUT/'jobs'/job['id']/'result.json');cp=ROOT/r['checkpoint']['path'];assert sha(cp)==r['checkpoint']['sha256'];m=app.backend('A').load(cp)
        scores={k:evaluate(m,d) for k,d in datasets.items()}
        new_pass=all(scores['new']['pooled'][k]>baseline['new']['pooled'][k]+1e-8 for k in ['macro_f1','accuracy']);old_pass=all(scores['old']['pooled'][k]>=baseline['old']['pooled'][k]-1e-12 for k in ['macro_f1','accuracy'])
        records.append(dict(id=job['id'],arm=job['arm'],seed=job['seed'],metrics=scores,checkpoint=r['checkpoint'],new_passed=new_pass,old_preserved=old_pass))
        if job['seed']==42:
            only=model();guard.initialize(only,data('source',only)['x'],data('source',only)['y'],job['guard'])
            for _ in range(job['guard']['ramp_epochs']):guard.advance(only)
            ablations[job['arm']]={k:evaluate(only,d) for k,d in datasets.items()}
    arms={}
    for arm in {r['arm'] for r in records}:
        rs=[r for r in records if r['arm']==arm];arms[arm]=dict(new_passed_all=all(r['new_passed'] for r in rs),old_preserved_all=all(r['old_preserved'] for r in rs),mean_new_macro_f1=float(np.mean([r['metrics']['new']['pooled']['macro_f1'] for r in rs])))
    eligible=[a for a,v in arms.items() if v['new_passed_all']];strict=[a for a in eligible if arms[a]['old_preserved_all']]
    chosen=max(strict,key=lambda a:arms[a]['mean_new_macro_f1']) if strict else None;tradeoff=max(eligible,key=lambda a:arms[a]['mean_new_macro_f1']) if eligible else None
    save(dest,dict(parent=baseline,candidates=records,arms=arms,selected_strict=chosen,selected_tradeoff=tradeoff,inference_only_ablation=ablations,development_reused_for_selection=True,sealed_test_scored=False))
    print(json.dumps(dict(arms=arms,strict=chosen,tradeoff=tradeoff)),flush=True)
    for r in records:
        print(r['id'],{s:{k:v['pooled'][k] for k in ['macro_f1','accuracy']} for s,v in r['metrics'].items()},flush=True)
if __name__=='__main__':{'freeze':freeze,'train':train,'evaluate':assess}[sys.argv[1]]()
