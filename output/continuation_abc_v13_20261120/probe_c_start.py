from probe import *
m,d=setup('C');m=app.backend('C').load(ROOT/PACK['C']/'checkpoint.npz');base=app.plans_for('C',m,d['train'])['condition_capacity'];out=OUT/'C-new-start';out.mkdir(exist_ok=True)
jobs=[(64,.00003,0.),(96,.00003,0.),(64,.0003,0.),(96,.0003,0.),(128,.0003,0.),(64,.00003,.1),(96,.00003,.1),(128,.00003,.1)]
for width,l2,mix in jobs:
 name=f'h{width}-l2{l2}-mix{mix}';folder=out/name;folder.mkdir(exist_ok=True)
 if (folder/'result.json').exists():continue
 plan=dict(base,hidden=width,l2=l2,mixup_alpha=mix,mixup_probability=.5 if mix else 0.,max_epochs=96,patience=24)
 r=app.execute('C',copy.deepcopy(m),d['train'],d['validation'],plan,folder,600)
 s=dict(name=name,plan=plan,**{k:r[k] for k in ('parent','selected','best_epoch','epochs','seconds')});app.write_json(folder/'result.json',s)
 print(name,s['selected'],s['best_epoch'],flush=True)
