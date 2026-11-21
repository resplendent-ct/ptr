from probe import *
m,d=setup('B');base=app.plans_for('B',m,d['train'])['log_physics'];out=OUT/'B-capacity';out.mkdir(exist_ok=True)
for width in (64,128):
 for lr in (.001,.0003):
  for pair in (0.,.2,.5):
   name=f'h{width}-lr{lr}-p{pair}';folder=out/name;folder.mkdir(exist_ok=True)
   if (folder/'result.json').exists():continue
   plan=dict(base,hidden=width,learning_rate=lr,pair_weight=pair,pair_local_minutes=120.,max_epochs=64,patience=24)
   r=app.execute('B',copy.deepcopy(m),d['train'],d['validation'],plan,folder,600)
   s=dict(name=name,plan=plan,**{k:r[k] for k in ('parent','selected','best_epoch','epochs','seconds')});app.write_json(folder/'result.json',s)
   print(name,s['selected'],s['best_epoch'],flush=True)
