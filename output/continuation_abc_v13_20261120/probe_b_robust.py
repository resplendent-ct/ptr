from probe import *
m,d=setup('B');m=app.backend('B').load(OUT/'B-historical-training/wide_grouped/checkpoint.npz');base=json.loads((OUT/'B-historical-training/wide_grouped/result.json').read_text())['plan'];out=OUT/'B-robust';out.mkdir(exist_ok=True)
for lr in (.0005,.0001):
 for huber in (.1,.3,.8):
  for group_weight in (0.,.1):
   name=f'lr{lr}-huber{huber}-g{group_weight}';folder=out/name;folder.mkdir(exist_ok=True)
   if (folder/'result.json').exists():continue
   plan=dict(base,learning_rate=lr,huber_delta=huber,group_mean_weight=group_weight,max_epochs=192,patience=64)
   r=app.execute('B',copy.deepcopy(m),d['train'],d['validation'],plan,folder,600)
   s=dict(name=name,plan=plan,**{k:r[k] for k in ('parent','selected','best_epoch','epochs','seconds')});app.write_json(folder/'result.json',s)
   print(name,s['selected'],s['best_epoch'],flush=True)
