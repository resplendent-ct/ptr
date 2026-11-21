from probe import *
key=sys.argv[1];m,d=setup(key);m=app.backend(key).load(ROOT/PACK[key]/'checkpoint.npz')
base=app.plans_for(key,m,d['train'])['log_physics' if key=='B' else 'condition_capacity']
out=OUT/(key+'-historical-training');out.mkdir(exist_ok=True)
jobs=([('wide_grouped',dict(hidden=128,learning_rate=.001,max_epochs=770,patience=160,pair_weight=.5,late_over_weight=1.,saturation_weight=.001,aux_weight=.01,initialize_all_features=1)),
       ('wide_primary',dict(hidden=128,learning_rate=.001,max_epochs=400,patience=100,pair_weight=.5,late_over_weight=1.,saturation_weight=.001,initialize_all_features=1))] if key=='B' else
      [('hidden_engine_pairs',dict(hidden_regularization=1,initialize_all_features=1,source_condition_scale=1,pair_weight=.3,pair_scope='engine',max_epochs=256,patience=96,lr_decay_epochs=256,lr_end_ratio=.1)),
       ('hidden_primary',dict(hidden_regularization=1,initialize_all_features=1,source_condition_scale=1,max_epochs=192,patience=64,lr_decay_epochs=192,lr_end_ratio=.1))])
for name,changes in jobs:
 folder=out/name;folder.mkdir(exist_ok=True)
 if (folder/'result.json').exists():continue
 model=copy.deepcopy(m)
 if key=='B':model.meta['batch_size']=512
 plan=dict(base,**changes);r=app.execute(key,model,d['train'],d['validation'],plan,folder,600)
 s=dict(name=name,plan=plan,**{k:r[k] for k in ('parent','selected','best_epoch','epochs','seconds')});app.write_json(folder/'result.json',s)
 print(name,s['selected'],s['best_epoch'],s['epochs'],flush=True)
