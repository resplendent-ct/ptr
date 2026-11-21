"""Source residual correction to reduce the direct expert's device bias."""
from common import *
def freeze_protocol():
    target=OUT/'protocol.json'
    if target.exists():raise FileExistsError(target)
    write(target,dict(frozen_at=datetime.now(timezone.utc).isoformat(),runtime=runtime(),driver_sha256=sha(Path(__file__)),parent_sha256=sha(ROOT/PARENTS['B']),
        modes=['residual'],alphas=[1000.,10000.],seeds=[42,43,44],epochs=32,learning_rate=.00001,anchor=10.,
        rationale='v15 direct source expert reduces aggregate development error but worsens smaller bearings. Fit only the remaining source error with a ridge penalty, as the prior v13 residual diagnostic suggested. 1e4 is a stronger regularization control, not external-data tuning.',
        selection='Predefined seed42 plus mean and >=2/3 seeds must improve aggregate RMSE and preserve aggregate MAE. Among eligible candidates prefer minimum source-device dispersion; report all per-device regressions. This is reused development data.',external_scored=False,audit_scored=False,platform_submitted=False,paid_calls=0))
def run_jobs():
    reg=read(OUT/'protocol.json');assert runtime()==reg['runtime'];assert sha(Path(__file__))==reg['driver_sha256']
    base=read(ROOT/'output/continuation_abc_v13_20261120/B-historical-training/wide_grouped/result.json')['plan'];source=rows('B','train');worker=importlib.import_module(app.PACKAGES['B']+'.worker')
    for alpha in reg['alphas']:
        for seed in reg['seeds']:
            name=f'B-residual-alpha{alpha}-seed{seed}';folder=OUT/'jobs'/name;folder.mkdir(parents=True,exist_ok=True)
            if (folder/'result.json').exists():continue
            m=app.backend('B').load(ROOT/PARENTS['B']);parent=copy.deepcopy(m);d=app.rows_data(source,m)
            teacher=parent.forward(parent.normalized(d['x']))[1][:,0].copy();initial=m.predict(d['x'])
            source_polynomial.initialize(m,d['x'],d['y'],dict(count=20,alpha=alpha,strength=1.,mode='residual'));assert np.array_equal(initial,m.predict(d['x']))
            p=dict(base,training_seed=seed,distill_weight=10.);trace=[];start=time.monotonic()
            for epoch in range(1,33):
                rate=.00001*(.1+.9*.5*(1+math.cos(math.pi*(epoch-1)/31)));p['learning_rate']=rate;m.meta['learning_rate']=rate;before=app.epoch_snapshot(m,parent)
                loss,obj=worker.fit_epoch(m,d,p,teacher);update=app.require_epoch_update(m,before)
                trace.append(dict(epoch=epoch,source_loss=loss,source_objective=obj,learning_rate=rate,update=update,polynomial_loss=m.meta['source_polynomial']['last_source_loss'],backbone_distance=math.sqrt(sum(float(np.square(m.params[k]-parent.params[k]).sum()) for k in ('w1','b1','w2','b2')))))
            m.save(folder/'last.npz');cp=dict(path=str((folder/'last.npz').relative_to(ROOT)),sha256=sha(folder/'last.npz'))
            error=m.predict(d['x'])-d['y'];device_rmse=[float(np.sqrt(np.mean(error[d['groups']==g]**2))) for g in np.unique(d['groups'])]
            write(folder/'result.json',dict(id=name,task='B',seed=seed,alpha=alpha,epochs=32,source_device_rmse_dispersion=float(np.std(device_rmse)),checkpoint=cp,trace=trace,seconds=time.monotonic()-start,migration_delta=0.,steps_added=m.meta['steps']-parent.meta['steps'],external_scored=False));print('TRAINED',name,flush=True)
def evaluate_jobs():
    reg=read(OUT/'protocol.json');p=OUT/'evaluation.json'
    if p.exists():raise FileExistsError(p)
    results=[read(OUT/'jobs'/f'B-residual-alpha{a}-seed{s}'/'result.json') for a in reg['alphas'] for s in reg['seeds']]
    write(OUT/'frozen-endpoints.json',{r['id']:r['checkpoint'] for r in results})
    parent=app.backend('B').load(ROOT/PARENTS['B']);d=app.rows_data(rows('B','validation'),parent);pm=app.measure('B',parent,d);arms={}
    def device_metrics(m):
        e=m.predict(d['x'])-d['y'];return {g:dict(rmse=float(np.sqrt(np.mean(e[d['groups']==g]**2))),mae=float(np.mean(abs(e[d['groups']==g])))) for g in np.unique(d['groups'])}
    for r in results:
        cp=r['checkpoint'];assert sha(ROOT/cp['path'])==cp['sha256'];m=app.backend('B').load(ROOT/cp['path']);metrics=app.measure('B',m,d)
        arms.setdefault(str(r['alpha']),[]).append(dict(seed=r['seed'],metrics=metrics,devices=device_metrics(m),checkpoint=cp,source_dispersion=r['source_device_rmse_dispersion'],passed=bool(app.improves('B',metrics,pm))))
    summary={}
    for arm,entries in arms.items():
        mean={k:float(np.mean([e['metrics'][k] for e in entries])) for k in pm};wins=sum(e['passed'] for e in entries)
        summary[arm]=dict(entries=entries,mean=mean,wins=wins,source_dispersion=float(np.mean([e['source_dispersion'] for e in entries])),eligible=bool(next(e for e in entries if e['seed']==42)['passed'] and app.improves('B',mean,pm) and wins>=2))
    write(p,dict(parent=pm,parent_devices=device_metrics(parent),arms=summary,development_is_reused_tuning=True,external_scored=False,audit_scored=False));print(json.dumps({k:{f:v[f] for f in ('mean','wins','eligible')} for k,v in summary.items()}),flush=True)
if __name__=='__main__':{'freeze':freeze_protocol,'train':run_jobs,'evaluate':evaluate_jobs}[sys.argv[1]]()
