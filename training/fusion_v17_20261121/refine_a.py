"""Documented second stage: longer fusion-aware, class-balanced continuation."""
from train import *
def freeze_refinement():
    p=OUT/'A-refinement-protocol.json'
    if p.exists():raise FileExistsError(p)
    write(p,dict(frozen_at=datetime.now(timezone.utc).isoformat(),prior_evaluation_sha256=sha(OUT/'A-evaluation.json'),runtime=runtime(),driver_sha256=sha(Path(__file__)),parent_sha256=sha(ROOT/PARENTS['A']),
        jobs=[dict(id=f'A-long-{arm}-seed{seed}',task='A',seed=seed,arm=arm,anchor=anchor,balance_power=balance,lr=.00002,epochs=256) for seed in (42,43,44) for arm,anchor,balance in [('anchored',1.,0.),('balanced',1.,.5),('balanced-trust',5.,.5)]],
        rationale='Stage1 improves one development decision in all seeds. Test fixed longer source continuation and inverse-square-root training class frequency weights for Macro-F1; no new validation-derived labels, calibration or expert retuning. Development remains reused tuning data.',gate=read(OUT/'protocol.json')['gate'],external_scored=False,audit_scored=False))
def run_refinement():
    reg=read(OUT/'A-refinement-protocol.json');assert runtime()==reg['runtime'];assert sha(Path(__file__))==reg['driver_sha256'];assert sha(ROOT/PARENTS['A'])==reg['parent_sha256']
    source=rows('A','train');cached=None
    for j in reg['jobs']:
        folder=OUT/'jobs'/j['id']
        if (folder/'result.json').exists():continue
        folder.mkdir(parents=True,exist_ok=True);m=app.backend('A').load(ROOT/PARENTS['A']);parent=copy.deepcopy(m);d=app.rows_data(source,m)
        if cached is None:cached=fusion.expert_evidence(m,d['x'],d['y'])
        teacher=gas_pair.softmax(parent.forward(parent.normalized(d['x']))[1]);counts=np.bincount(d['y'],minlength=6)
        weights=counts.astype(float)**(-j['balance_power']);weights=weights/weights.mean()
        trace=[];start=time.monotonic()
        for epoch in range(1,j['epochs']+1):
            rate=j['lr']*(.1+.9*.5*(1+math.cos(math.pi*(epoch-1)/(j['epochs']-1))));m.meta['learning_rate']=rate;snapshot=app.epoch_snapshot(m,parent)
            loss,extra=fusion.fit_epoch(m,d['x'],d['y'],cached,training_seed=j['seed'],teacher=teacher,anchor=j['anchor'],class_weights=weights)
            trace.append(dict(epoch=epoch,source_loss=float(loss),source_objective=float(loss),learning_rate=rate,update=app.require_epoch_update(m,snapshot),components=extra,backbone_distance=math.sqrt(sum(float(np.square(m.params[k]-parent.params[k]).sum()) for k in ('w1','b1','w2','b2')))))
        m.save(folder/'last.npz');loaded=app.backend('A').load(folder/'last.npz');np.testing.assert_array_equal(m.predict(d['x'][:32]),loaded.predict(d['x'][:32]))
        write(folder/'result.json',dict(**j,checkpoint=dict(path=str((folder/'last.npz').relative_to(ROOT)),sha256=sha(folder/'last.npz')),trace=trace,seconds=time.monotonic()-start,steps_added=m.meta['steps']-parent.meta['steps'],source_rows=len(source),source_class_weights=weights.tolist(),migration_delta=0.,optimizer_preserved=True,development_scored=False,external_scored=False))
        print('TRAINED',j['id'],'seconds',round(time.monotonic()-start,1),flush=True)
def evaluate_refinement():
    reg=read(OUT/'A-refinement-protocol.json');dest=OUT/'A-refinement-evaluation.json'
    if dest.exists():raise FileExistsError(dest)
    results=[read(OUT/'jobs'/j['id']/'result.json') for j in reg['jobs']];write(OUT/'A-refinement-frozen-endpoints.json',{r['id']:r['checkpoint'] for r in results})
    parent=app.backend('A').load(ROOT/PARENTS['A']);d=app.rows_data(rows('A','validation'),parent);pm=app.measure('A',parent,d);arms={}
    for r in results:
        cp=r['checkpoint'];assert sha(ROOT/cp['path'])==cp['sha256'];m=app.backend('A').load(ROOT/cp['path']);metrics=app.measure('A',m,d)
        arms.setdefault(r['arm'],[]).append(dict(seed=r['seed'],metrics=metrics,checkpoint=cp,passed=bool(app.improves('A',metrics,pm))))
    summaries={}
    for arm,entries in arms.items():
        mean={k:float(np.mean([e['metrics'][k] for e in entries])) for k in pm};wins=sum(e['passed'] for e in entries)
        summaries[arm]=dict(entries=entries,mean=mean,wins=wins,eligible=bool(next(e for e in entries if e['seed']==42)['passed'] and app.improves('A',mean,pm) and wins>=2))
    write(dest,dict(parent=pm,arms=summaries,development_is_reused_tuning=True,external_validation_scored=False,audit_scored=False));print(json.dumps({k:{f:v[f] for f in ('mean','wins','eligible')} for k,v in summaries.items()}),flush=True)
if __name__=='__main__':{'freeze':freeze_refinement,'train':run_refinement,'evaluate':evaluate_refinement}[sys.argv[1]]()
