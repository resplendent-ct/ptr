"""Fixed endpoints, three seeds; original development is explicitly tuning data.

No external dataset is read. Frozen source folds are incremental diagnostics,
not unseen-device tests: the inherited parent already saw their labels.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'): os.environ[k]='1'
import argparse, copy, hashlib, importlib, json, math, sys, time
from datetime import datetime, timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'output/continuation_averaging_v15_20261120'
PKG=ROOT/'artifacts/contest-abc-averaging-v15'
sys.path[:0]=[str(PKG),str(PKG/'official-sdk')]
import numpy as np
import contest_submission as app
import source_polynomial
PACK={'B':'cpu-b-rul-20261110-v1','C':'cpu-c-guide-20261110-v1'}
PARENTS={'B':'output/continuation_abc_v13_20261120/B-historical-training/wide_grouped/checkpoint.npz','C':'output/continuation_abc_v13_20261120/C-source-replay/checkpoint.npz'}
def read(p): return json.loads(p.read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v): p.parent.mkdir(parents=True,exist_ok=True);app.write_json(p,v)
def rows(k,s): return [json.loads(l) for l in (ROOT/PACK[k]/'public'/(s+'.jsonl')).read_text().splitlines()]
def runtime(): return {str(p.relative_to(PKG)):sha(p) for p in sorted(PKG.rglob('*.py')) if not p.name.startswith('test_') and '__pycache__' not in p.parts}
def freeze():
    p=OUT/'protocol.json'
    if p.exists(): raise FileExistsError(p)
    jobs=[]
    for seed in (42,43,44):
        for arm in ('matched','polynomial'):
            jobs.append(dict(id=f'B-{arm}-seed{seed}',task='B',seed=seed,arm=arm,epochs=16,lr=.0001))
        for lr in (.0005,.001):
            jobs.append(dict(id=f'C-swa-lr{lr}-seed{seed}',task='C',seed=seed,arm='swa',epochs=128,lr=lr,cycle=16,average_start=32))
    plans={k:read(ROOT/('output/continuation_abc_v13_20261120/B-historical-training/wide_grouped/result.json' if k=='B' else 'output/continuation_abc_v13_20261120/C-source-replay/result.json'))['plan'] for k in 'BC'}
    write(p,dict(version=1,frozen_at=datetime.now(timezone.utc).isoformat(),runtime=runtime(),driver_sha256=sha(Path(__file__)),parents={k:dict(path=v,sha256=sha(ROOT/v)) for k,v in PARENTS.items()},jobs=jobs,plans=plans,polynomial=dict(count=20,alpha=1000.,strength=.1),
        basis='B uses the previously observed v13 source-fit diagnostic; this is a true-continuation replication, not an unseen development result. C uses SWA-style cyclical Adam parameter averaging, a method adaptation rather than an exact paper reproduction.',
        swa_paper='https://proceedings.mlr.press/r16/izmailov18a.html',
        gates='Do not rank seeds. Fixed seed42 and 3-seed mean must both improve parent RMSE without increasing MAE; at least 2/3 seeds must pass. Source folds diagnose incremental forgetting and cannot fairly be gated against a parent that saw the held labels; report separately. All failed candidates retained. A keeps existing historical best.',
        external_validation_scored=False,audit_scored=False,platform_submitted=False,paid_calls=0))
    print('FROZEN',len(jobs),sum(j['epochs'] for j in jobs),flush=True)
def plan_for(key,reg,job):
    p=copy.deepcopy(reg['plans'][key]);p.update(training_seed=job['seed'],learning_rate=job['lr'])
    if key=='C':p.update(vectorized_pairs=True,lr_decay_epochs=0,cosine_schedule=0,lr_end_ratio=1.)
    return p
def run(key):
    reg=read(OUT/'protocol.json');assert runtime()==reg['runtime'];assert sha(Path(__file__))==reg['driver_sha256']
    parent_path=ROOT/PARENTS[key];assert sha(parent_path)==reg['parents'][key]['sha256']
    source=rows(key,'train')
    for job in reg['jobs']:
        if job['task']!=key:continue
        folder=OUT/'jobs'/job['id']
        if (folder/'result.json').exists():continue
        folder.mkdir(parents=True,exist_ok=True)
        m=app.backend(key).load(parent_path);parent=copy.deepcopy(m);d=app.rows_data(source,m);p=plan_for(key,reg,job)
        before=m.predict(d['x']);m.meta['augmentation_epoch_origin']=m.meta['epochs']
        if job['arm']=='polynomial':source_polynomial.initialize(m,d['x'],d['y'],reg['polynomial'])
        assert np.array_equal(before,m.predict(d['x']))
        for field in ('params','first','second'):
            for name,value in getattr(parent,field).items():np.testing.assert_array_equal(value,getattr(m,field)[name])
        worker=importlib.import_module(app.PACKAGES[key]+'.worker');trace=[];start=time.monotonic();avg=None;n=0
        for epoch in range(1,job['epochs']+1):
            rate=job['lr']*(.1+.9*.5*(1+math.cos(math.pi*(epoch-1)/15))) if key=='B' else job['lr']*(.1+.9*.5*(1+math.cos(math.pi*((epoch-1)%job['cycle'])/(job['cycle']-1))))
            p['learning_rate']=rate;m.meta['learning_rate']=rate;snapshot=app.epoch_snapshot(m,parent)
            loss,obj=worker.fit_epoch(m,d,p);update=app.require_epoch_update(m,snapshot)
            if key=='C' and epoch>=job['average_start'] and epoch%job['cycle']==0:
                n+=1
                if avg is None:avg={k:v.copy() for k,v in m.params.items()}
                else:
                    for k in avg:avg[k]+=(m.params[k]-avg[k])/n
            trace.append(dict(epoch=epoch,source_loss=float(loss),source_objective=float(obj),learning_rate=rate,update=update,average_count=n,polynomial_loss=m.meta.get('source_polynomial',{}).get('last_source_loss'),backbone_distance=math.sqrt(sum(float(np.square(m.params[k]-parent.params[k]).sum()) for k in ('w1','b1','w2','b2')))))
            if epoch%16==0:print(job['id'],'EPOCH',epoch,'seconds',round(time.monotonic()-start,1),flush=True)
        m.save(folder/'last.npz');checkpoints={'last':dict(path=str((folder/'last.npz').relative_to(ROOT)),sha256=sha(folder/'last.npz'))}
        if avg is not None:
            m.params=avg
            m.meta['weight_averaging']=dict(method='cyclic-Adam-SWA-adaptation',count=n,start=job['average_start'],period=job['cycle'],optimizer='Last live Adam moments/age retained; no reset or averaging of moments.',last_sha256=sha(folder/'last.npz'))
            m.save(folder/'averaged.npz');checkpoints['averaged']=dict(path=str((folder/'averaged.npz').relative_to(ROOT)),sha256=sha(folder/'averaged.npz'))
        for item in checkpoints.values():
            z=app.backend(key).load(ROOT/item['path']);assert np.isfinite(z.predict(d['x'][:64])).all()
        write(folder/'result.json',dict(**job,checkpoints=checkpoints,trace=trace,seconds=time.monotonic()-start,steps_added=m.meta['steps']-parent.meta['steps'],migration_delta=0.,source_rows=len(source),optimizer_preserved=True,development_scored=False,external_scored=False))
def evaluate(key):
    reg=read(OUT/'protocol.json');jobs=[j for j in reg['jobs'] if j['task']==key];dest=OUT/(key+'-evaluation.json')
    if dest.exists():raise FileExistsError('Endpoints already evaluated; do not overwrite')
    results=[read(OUT/'jobs'/j['id']/'result.json') for j in jobs]
    write(OUT/(key+'-frozen-endpoints.json'),{r['id']:r['checkpoints'] for r in results})
    parent=app.backend(key).load(ROOT/PARENTS[key]);d=app.rows_data(rows(key,'validation'),parent);pm=app.measure(key,parent,d);arms={}
    for r in results:
        for kind,c in r['checkpoints'].items():
            assert sha(ROOT/c['path'])==c['sha256'];m=app.backend(key).load(ROOT/c['path']);metrics=app.measure(key,m,d)
            arm=r['arm'] if key=='B' else str(r['lr'])+'-'+kind
            arms.setdefault(arm,[]).append(dict(seed=r['seed'],metrics=metrics,checkpoint=c,passed=bool(app.improves(key,metrics,pm))))
    summaries={}
    for name,entries in arms.items():
        mean={k:float(np.mean([e['metrics'][k] for e in entries])) for k in pm};wins=sum(e['passed'] for e in entries)
        ok=next(e for e in entries if e['seed']==42)['passed'] and app.improves(key,mean,pm) and wins>=2
        summaries[name]=dict(entries=entries,mean=mean,wins=wins,eligible=bool(ok))
    write(dest,dict(parent=pm,arms=summaries,external_validation_scored=False,audit_scored=False,development_is_tuning=True));print(json.dumps({k:{f:v[f] for f in ('mean','wins','eligible')} for k,v in summaries.items()}),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['freeze','B','C','evaluate-B','evaluate-C']);a=p.parse_args()
    if a.command=='freeze':freeze()
    elif a.command.startswith('evaluate'):evaluate(a.command[-1])
    else:run(a.command)
