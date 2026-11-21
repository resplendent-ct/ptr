"""A-priority, C-secondary true continuation with frozen three-seed endpoints."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import copy,hashlib,importlib,json,math,sys,time
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[2];PKG=ROOT/'artifacts/contest-abc-fusion-v17';OUT=ROOT/'output/continuation_fusion_v17_20261121'
sys.path[:0]=[str(PKG),str(PKG/'official-sdk')]
import numpy as np
import contest_submission as app
import fusion_training as fusion
import gas_pair
PACK={'A':'cpu-a-guide-20261110-v1','C':'cpu-c-guide-20261110-v1'}
PARENTS={'A':'output/continuation_a_v12_20261120/final-rounds/A/round-8/candidate/checkpoint.npz','C':'output/continuation_abc_v13_20261120/C-source-replay/checkpoint.npz'}
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):p.parent.mkdir(parents=True,exist_ok=True);app.write_json(p,v)
def rows(k,split):return [json.loads(l) for l in (ROOT/PACK[k]/'public'/(split+'.jsonl')).read_text().splitlines()]
def runtime():return {str(p.relative_to(PKG)):sha(p) for p in sorted(PKG.rglob('*.py')) if not p.name.startswith('test_') and '__pycache__' not in p.parts}
def freeze():
    p=OUT/'protocol.json'
    if p.exists():raise FileExistsError(p)
    jobs=[]
    for seed in (42,43,44):
        for lr in (.00002,.0001):
            for arm,anchor in [('matched',0.),('fusion',0.),('fusion-anchor',1.)]:
                jobs.append(dict(id=f'A-{arm}-lr{lr}-seed{seed}',task='A',seed=seed,lr=lr,arm=arm,anchor=anchor,epochs=64))
        for anchor in (0.,10.):jobs.append(dict(id=f'C-anchor{anchor}-seed{seed}',task='C',seed=seed,lr=.00001,arm=f'anchor{anchor}',anchor=anchor,epochs=32))
    write(p,dict(frozen_at=datetime.now(timezone.utc).isoformat(),runtime=runtime(),driver_sha256=sha(Path(__file__)),parents={k:dict(path=v,sha256=sha(ROOT/v)) for k,v in PARENTS.items()},jobs=jobs,
        source_sha256={k:sha(ROOT/PACK[k]/'public/train.jsonl') for k in PACK},c_plan=read(ROOT/'output/continuation_abc_v13_20261120/C-source-replay/result.json')['plan'],
        rationale='A: match the source training objective to deployed gated expert fusion, with exact label-deleted ridge predictions and exact-match exclusion for source pair evidence. C: small source Adam updates with fixed-parent prediction anchoring, inspired by Learning without Forgetting; regression adaptation, not an exact reproduction.',paper='https://arxiv.org/abs/1606.09282',
        gate='A: higher Macro-F1 and no accuracy loss. C: RMSE lower by >0.001 and MAE no worse. Fixed seed42, three-seed mean, and >=2/3 seeds must all satisfy the gate. No seed ranking; development is reused tuning data.',
        added_external_training_rows=0,external_validation_scored=False,audit_scored=False,paid_calls=0,platform_submitted=False))
    print('FROZEN',len(jobs),sum(j['epochs'] for j in jobs),flush=True)
def run(key):
    reg=read(OUT/'protocol.json');assert runtime()==reg['runtime'];assert sha(Path(__file__))==reg['driver_sha256']
    assert sha(ROOT/PARENTS[key])==reg['parents'][key]['sha256'];assert sha(ROOT/PACK[key]/'public/train.jsonl')==reg['source_sha256'][key]
    source=rows(key,'train');cached=None
    for j in reg['jobs']:
        if j['task']!=key:continue
        folder=OUT/'jobs'/j['id']
        if (folder/'result.json').exists():continue
        folder.mkdir(parents=True,exist_ok=True);m=app.backend(key).load(ROOT/PARENTS[key]);parent=copy.deepcopy(m);d=app.rows_data(source,m)
        before=m.predict(d['x']);m.meta['augmentation_epoch_origin']=m.meta['epochs']
        assert np.array_equal(before,m.predict(d['x']))
        if key=='A':
            if cached is None:cached=fusion.expert_evidence(m,d['x'],d['y'])
            teacher=gas_pair.softmax(parent.forward(parent.normalized(d['x']))[1])
        else:
            teacher=parent.forward(parent.normalized(d['x']))[1][:,0].copy()
            worker=importlib.import_module(app.PACKAGES[key]+'.worker')
            plan=dict(reg['c_plan'],vectorized_pairs=True,lr_decay_epochs=0,cosine_schedule=0,lr_end_ratio=1.,training_seed=j['seed'],source_anchor_weight=j['anchor'])
        trace=[];start=time.monotonic()
        for epoch in range(1,j['epochs']+1):
            rate=j['lr']*(.1+.9*.5*(1+math.cos(math.pi*(epoch-1)/(j['epochs']-1))));m.meta['learning_rate']=rate;snapshot=app.epoch_snapshot(m,parent);extra={}
            if key=='A':
                if j['arm']=='matched':loss=m.fit(d['x'],d['y'],1,training_seed=j['seed'])[0]
                else:loss,extra=fusion.fit_epoch(m,d['x'],d['y'],cached,training_seed=j['seed'],teacher=teacher,anchor=j['anchor'])
                objective=loss
            else:
                plan['learning_rate']=rate;loss,objective=worker.fit_epoch(m,d,plan,teacher)
            update=app.require_epoch_update(m,snapshot)
            trace.append(dict(epoch=epoch,source_loss=float(loss),source_objective=float(objective),learning_rate=rate,update=update,components=extra,backbone_distance=math.sqrt(sum(float(np.square(m.params[k]-parent.params[k]).sum()) for k in ('w1','b1','w2','b2')))))
        m.save(folder/'last.npz');loaded=app.backend(key).load(folder/'last.npz');np.testing.assert_array_equal(m.predict(d['x'][:32]),loaded.predict(d['x'][:32]))
        write(folder/'result.json',dict(**j,checkpoint=dict(path=str((folder/'last.npz').relative_to(ROOT)),sha256=sha(folder/'last.npz')),trace=trace,seconds=time.monotonic()-start,steps_added=m.meta['steps']-parent.meta['steps'],source_rows=len(source),migration_delta=0.,optimizer_preserved=True,development_scored=False,external_scored=False))
        print('TRAINED',j['id'],'seconds',round(time.monotonic()-start,1),flush=True)
def evaluate(key):
    reg=read(OUT/'protocol.json');dest=OUT/(key+'-evaluation.json')
    if dest.exists():raise FileExistsError(dest)
    results=[read(OUT/'jobs'/j['id']/'result.json') for j in reg['jobs'] if j['task']==key]
    write(OUT/(key+'-frozen-endpoints.json'),{r['id']:r['checkpoint'] for r in results})
    parent=app.backend(key).load(ROOT/PARENTS[key]);d=app.rows_data(rows(key,'validation'),parent);pm=app.measure(key,parent,d);arms={}
    for r in results:
        cp=r['checkpoint'];assert sha(ROOT/cp['path'])==cp['sha256'];m=app.backend(key).load(ROOT/cp['path']);metrics=app.measure(key,m,d)
        arm=r['arm']+'-lr'+str(r['lr']);arms.setdefault(arm,[]).append(dict(seed=r['seed'],metrics=metrics,checkpoint=cp,passed=bool(app.improves(key,metrics,pm))))
    summaries={}
    for arm,entries in arms.items():
        mean={k:float(np.mean([e['metrics'][k] for e in entries])) for k in pm};wins=sum(e['passed'] for e in entries)
        summaries[arm]=dict(entries=entries,mean=mean,wins=wins,eligible=bool(next(e for e in entries if e['seed']==42)['passed'] and app.improves(key,mean,pm) and wins>=2))
    write(dest,dict(parent=pm,arms=summaries,development_is_reused_tuning=True,external_validation_scored=False,audit_scored=False));print(json.dumps({k:{f:v[f] for f in ('mean','wins','eligible')} for k,v in summaries.items()}),flush=True)
if __name__=='__main__':
    cmd=sys.argv[1]
    if cmd=='freeze':freeze()
    elif cmd.startswith('evaluate-'):evaluate(cmd[-1])
    else:run(cmd)
