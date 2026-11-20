"""Stage 2: smaller source steps with a fixed-parent function anchor.

Stage 1 full endpoint scores motivated this documented refinement. Development
is reused tuning data, never an independent test. No external data access.
"""
from train import *
def freeze_refinement():
    p=OUT/'B-refinement-protocol.json'
    if p.exists():raise FileExistsError(p)
    write(p,dict(frozen_at=datetime.now(timezone.utc).isoformat(),prior_evaluation_sha256=sha(OUT/'B-evaluation.json'),runtime=runtime(),driver_sha256=sha(Path(__file__)),
        parent_sha256=sha(ROOT/PARENTS['B']),epochs=32,learning_rate=.00001,anchors=[0.,10.],seeds=[42,43,44],polynomial=dict(count=20,alpha=1000.,strength=.1),
        rationale='Original-objective continuation at 1e-4 erases the polynomial gain. Reduce step size by ten and compare a source-only fixed-parent prediction penalty. Keep all original source objectives and Adam moments. No tiny fake update: 448 actual minibatch steps per job.',
        gate='Same primary RMSE and secondary MAE gate as stage1, fixed seed42 and mean and >=2/3 seeds. Development reused, external/audit remain unscored.'))
def run_refinement():
    reg=read(OUT/'B-refinement-protocol.json');assert sha(Path(__file__))==reg['driver_sha256'];assert runtime()==reg['runtime']
    source=rows('B','train');base=read(OUT/'protocol.json')['plans']['B'];worker=importlib.import_module(app.PACKAGES['B']+'.worker')
    for anchor in reg['anchors']:
        for seed in reg['seeds']:
            name=f'B-refine-anchor{anchor}-seed{seed}';folder=OUT/'jobs'/name;folder.mkdir(parents=True,exist_ok=True)
            if (folder/'result.json').exists():continue
            m=app.backend('B').load(ROOT/PARENTS['B']);parent=copy.deepcopy(m);d=app.rows_data(source,m)
            teacher=parent.forward(parent.normalized(d['x']))[1][:,0].copy()
            original=m.predict(d['x']);source_polynomial.initialize(m,d['x'],d['y'],reg['polynomial']);assert np.array_equal(original,m.predict(d['x']))
            m.meta['augmentation_epoch_origin']=m.meta['epochs'];p=dict(base,training_seed=seed,distill_weight=anchor)
            trace=[];start=time.monotonic()
            for epoch in range(1,reg['epochs']+1):
                rate=reg['learning_rate']*(.1+.9*.5*(1+math.cos(math.pi*(epoch-1)/(reg['epochs']-1))))
                p['learning_rate']=rate;m.meta['learning_rate']=rate;snapshot=app.epoch_snapshot(m,parent)
                loss,obj=worker.fit_epoch(m,d,p,teacher);update=app.require_epoch_update(m,snapshot)
                trace.append(dict(epoch=epoch,source_loss=float(loss),source_objective=float(obj),learning_rate=rate,update=update,polynomial_loss=m.meta['source_polynomial']['last_source_loss'],backbone_distance=math.sqrt(sum(float(np.square(m.params[k]-parent.params[k]).sum()) for k in ('w1','b1','w2','b2')))))
            m.save(folder/'last.npz');cp=dict(path=str((folder/'last.npz').relative_to(ROOT)),sha256=sha(folder/'last.npz'))
            write(folder/'result.json',dict(id=name,task='B',arm=f'anchor{anchor}',seed=seed,epochs=reg['epochs'],checkpoints={'last':cp},trace=trace,seconds=time.monotonic()-start,steps_added=m.meta['steps']-parent.meta['steps'],migration_delta=0.,optimizer_preserved=True,source_rows=len(source),development_scored=False,external_scored=False))
            print('TRAINED',name,flush=True)
def evaluate_refinement():
    reg=read(OUT/'B-refinement-protocol.json');dest=OUT/'B-refinement-evaluation.json'
    if dest.exists():raise FileExistsError(dest)
    results=[read(OUT/'jobs'/f'B-refine-anchor{a}-seed{s}'/'result.json') for a in reg['anchors'] for s in reg['seeds']]
    write(OUT/'B-refinement-frozen-endpoints.json',{r['id']:r['checkpoints'] for r in results})
    parent=app.backend('B').load(ROOT/PARENTS['B']);d=app.rows_data(rows('B','validation'),parent);pm=app.measure('B',parent,d);arms={}
    for r in results:
        cp=r['checkpoints']['last'];assert sha(ROOT/cp['path'])==cp['sha256'];m=app.backend('B').load(ROOT/cp['path']);metrics=app.measure('B',m,d)
        arms.setdefault(r['arm'],[]).append(dict(seed=r['seed'],metrics=metrics,checkpoint=cp,passed=bool(app.improves('B',metrics,pm))))
    summary={}
    for arm,entries in arms.items():
        mean={k:float(np.mean([e['metrics'][k] for e in entries])) for k in pm};wins=sum(e['passed'] for e in entries)
        summary[arm]=dict(entries=entries,mean=mean,wins=wins,eligible=bool(next(e for e in entries if e['seed']==42)['passed'] and app.improves('B',mean,pm) and wins>=2))
    write(dest,dict(parent=pm,arms=summary,development_is_reused_tuning=True,external_validation_scored=False,audit_scored=False));print(json.dumps({k:{f:v[f] for f in ('mean','wins','eligible')} for k,v in summary.items()}),flush=True)
if __name__=='__main__':
    {'freeze':freeze_refinement,'train':run_refinement,'evaluate':evaluate_refinement}[sys.argv[1]]()
