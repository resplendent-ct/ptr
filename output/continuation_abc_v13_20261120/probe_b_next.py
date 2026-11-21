from probe import *
m,d=setup('B');m=app.backend('B').load(OUT/'B-capacity/h128-lr0.001-p0.2/checkpoint.npz');base=app.plans_for('B',m,d['train'])['log_physics'];out=OUT/'B-next';out.mkdir(exist_ok=True)
for lr in (.001,.0002):
 for headlr in (.003,.0005):
  for pair in (0.,.2,.5):
   for noise in (0.,.03):
    name=f'lr{lr}-head{headlr}-p{pair}-n{noise}';folder=out/name;folder.mkdir(exist_ok=True)
    if (folder/'result.json').exists():continue
    plan=dict(base,learning_rate=lr,residual_learning_rate=headlr,pair_weight=pair,pair_local_minutes=120.,noise=noise,dropout=.05 if noise else 0.,max_epochs=64,patience=24)
    r=app.execute('B',copy.deepcopy(m),d['train'],d['validation'],plan,folder,600)
    s=dict(name=name,plan=plan,**{k:r[k] for k in ('parent','selected','best_epoch','epochs','seconds')});app.write_json(folder/'result.json',s)
    print(name,s['selected'],s['best_epoch'],flush=True)
