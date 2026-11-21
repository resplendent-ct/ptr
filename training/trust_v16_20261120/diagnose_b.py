"""Post-selection source-device stability diagnostics; no development access."""
from common import *
reg=dict(learning_rate=.00001,polynomial=dict(count=20,alpha=1000.,strength=1.,mode='residual'));source=rows('B','train')
parts=read(ROOT/'output/continuation_stability_v14_20261120/preregistration.json')['partitions']['B']
base=read(ROOT/'output/continuation_abc_v13_20261120/B-historical-training/wide_grouped/result.json')['plan'];worker=importlib.import_module(app.PACKAGES['B']+'.worker')
report=[]
for part in parts:
    folder=OUT/'source-diagnostics'/f"B-fold{part['fold']}";folder.mkdir(parents=True,exist_ok=True)
    if (folder/'result.json').exists():report.append(read(folder/'result.json'));continue
    m=app.backend('B').load(ROOT/PARENTS['B']);parent=copy.deepcopy(m)
    fit=app.rows_data([source[i] for i in part['fit_indices']],m);held=app.rows_data([source[i] for i in part['held_indices']],m)
    assert not set(fit['groups'])&set(held['groups'])
    teacher=parent.forward(parent.normalized(fit['x']))[1][:,0].copy()
    source_polynomial.initialize(m,fit['x'],fit['y'],reg['polynomial']);m.meta['augmentation_epoch_origin']=m.meta['epochs']
    p=dict(base,training_seed=42,distill_weight=10.);trace=[]
    for epoch in range(1,33):
        rate=reg['learning_rate']*(.1+.9*.5*(1+math.cos(math.pi*(epoch-1)/31)))
        p['learning_rate']=rate;m.meta['learning_rate']=rate;before=app.epoch_snapshot(m,parent)
        loss,obj=worker.fit_epoch(m,fit,p,teacher);update=app.require_epoch_update(m,before)
        trace.append(dict(epoch=epoch,source_loss=loss,source_objective=obj,learning_rate=rate,update=update))
    metrics=app.measure('B',m,held);m.meta['source_polynomial']['strength']=0.
    backbone_only=app.measure('B',m,held);pm=app.measure('B',parent,held)
    r=dict(fold=part['fold'],fit_rows=len(fit['y']),held_rows=len(held['y']),fit_devices=part['fit_groups'],held_devices=part['held_groups'],parent=pm,backbone_only=backbone_only,with_source_polynomial=metrics,trace=trace,limit='Inherited parent saw all source labels. This measures incremental forgetting; not independent generalization.',post_selection_diagnostic=True,development_accessed=False,external_accessed=False)
    write(folder/'result.json',r);report.append(r);print({k:v for k,v in r.items() if k not in ('trace','fit_devices','held_devices')},flush=True)
write(OUT/'B-source-diagnostics.json',dict(folds=report,means={kind:{k:float(np.mean([r[kind][k] for r in report])) for k in ('rmse','mae')} for kind in ('parent','backbone_only','with_source_polynomial')},selection_changed=False))
