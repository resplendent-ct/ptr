from probe import *
m,d=setup('C');m=app.backend('C').load(ROOT/PACK['C']/'checkpoint.npz');base=app.plans_for('C',m,d['train'])['condition_capacity']
folder=OUT/'C-source-replay';folder.mkdir(exist_ok=True)
plan=dict(base,hidden_regularization=1,initialize_all_features=1,source_condition_scale=1,pair_weight=.3,pair_scope='engine',max_epochs=300,patience=128,lr_decay_epochs=299,lr_end_ratio=.1,cosine_schedule=1,training_seed=43,augmentation_seed=0,rng_streams=0,sample_pairs_with_replacement=1)
r=app.execute('C',m,d['train'],d['validation'],plan,folder,600);s=dict(plan=plan,**{k:r[k] for k in ('parent','selected','best_epoch','epochs','seconds')});app.write_json(folder/'result.json',s);print(s,flush=True)
