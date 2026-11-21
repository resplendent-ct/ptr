"""A accuracy-first continuation and C bounded asymmetric-loss controls."""
from common import *


def parent_path(key):
    return ROOT/read(ROOT/f'output/platform_margin_v21_20261121/replay-{key}.json')['selected_checkpoint']


def a_score(model,data):
    return dict(app.measure('A',model,data),diagnostics=app.policy.diagnostics('A',model,data))


def slice_data(d, mask):
    return dict(d,x=d['x'][mask],y=d['y'][mask],groups=d['groups'][mask] if d.get('groups') is not None else None)


def a_evaluate(model,old,new,batches):
    return dict(old=a_score(model,old),temporal=a_score(model,new),
                by_batch={str(b):a_score(model,slice_data(new,batches==b)) for b in np.unique(batches)})


def a_run():
    key='A';folder=OUT/key;parent=parent_path(key);m=app.backend(key).load(parent)
    source,_,sp=dataset(key,'train',m);old,_,op=dataset(key,'validation',m)
    npth=ROOT/'data/local-temporal-validation-20261121/validation.jsonl'
    rows=[json.loads(s) for s in npth.read_text().splitlines() if s.strip()];new=app.rows_data(rows,m)
    batches=np.array([r['meta']['source_batch'] for r in rows]);assert set(batches)=={3,4,5,6}
    base=a_evaluate(m,old,new,batches)
    configs=[]
    for lr in [2e-5,1e-4]:
        for fixed in [True,False]:
            configs.append(dict(id=f'lr{lr}-{ "fixed" if fixed else "early"}',learning_rate=lr,fixed_endpoint=fixed,anchor=1.,weights=[1.]*6))
    configs.append(dict(id='balanced-early',learning_rate=2e-5,fixed_endpoint=False,anchor=1.,weights=[float(v) for v in np.clip(np.sqrt(len(source['y'])/(6*np.bincount(source['y']))),.5,2.)]))
    configs.append(dict(id='anchored-early',learning_rate=2e-5,fixed_endpoint=False,anchor=5.,weights=[1.]*6))
    protocol=dict(parent_sha256=sha(parent),configs=configs,max_epochs=48,patience=16,training='Batch1 only',
                  development='Batch2 early stop; Batch3-6 development ranking; all reused, not independent tests.',
                  sealed_batches=[7,8,9,10],sealed_scored=False,
                  selection='Require old and temporal Macro-F1 >= parent and accuracy >= parent, plus temporal accuracy strictly improves. Rank temporal accuracy. Confirm chosen arm on seeds42/43/44; deploy fixed seed42 only if all pass.',
                  hidden_accuracy_target=.9,source_rows=len(source['y']),data_sha256={str(p.relative_to(ROOT)):sha(p) for p in [sp,op,npth]})
    if (folder/'protocol.json').exists():assert read(folder/'protocol.json')==protocol
    else:save(folder/'protocol.json',protocol)
    save(folder/'parent.json',base)
    def run(cfg,seed):
        dest=folder/f"{cfg['id']}-seed{seed}"
        if (dest/'summary.json').exists():return read(dest/'summary.json')
        # The standalone fit uses an explicit seed without changing inherited optimizer age.
        model=app.backend(key).load(parent);seed_before=model.meta['seed'];model.meta['seed']=seed
        plan=dict(learning_rate=cfg['learning_rate'],hidden=model.meta['hidden'],input_dropout=0.,
                  max_epochs=48,patience=16,fixed_endpoint=cfg['fixed_endpoint'],fusion_anchor=cfg['anchor'],
                  class_weights=cfg['weights'],pair_preserve_strength=True,extend_margin_dictionary=True)
        dest.mkdir(parents=True,exist_ok=True);r=app.execute(key,model,source,old,plan,dest,3600.)
        cp=dest/'checkpoint.npz' if r['best_epoch'] else parent
        chosen=app.backend(key).load(cp);scores=a_evaluate(chosen,old,new,batches)
        passed=all(scores[s][k]>=base[s][k]-1e-12 for s in ['old','temporal'] for k in ['accuracy','macro_f1']) and scores['temporal']['accuracy']>base['temporal']['accuracy']+1e-12
        result=dict(id=cfg['id'],seed=seed,original_seed=seed_before,metrics=scores,passed=passed,training=r,
                    selected_checkpoint=str(cp.relative_to(ROOT)),sha256=sha(cp))
        save(dest/'summary.json',result)
        print('A',cfg['id'],seed,'old',scores['old']['accuracy'],'temporal',scores['temporal']['accuracy'],'pass',passed,flush=True)
        return result
    screen=[run(c,42) for c in configs];eligible=[r for r in screen if r['passed']]
    best=max(eligible,key=lambda r:r['metrics']['temporal']['accuracy']) if eligible else None
    confirmation=[]
    if best:
        cfg=next(c for c in configs if c['id']==best['id']);confirmation=[best]+[run(cfg,s) for s in [43,44]]
    accepted=bool(confirmation) and all(r['passed'] for r in confirmation)
    save(folder/'comparison.json',dict(parent=base,screen=screen,confirmation=confirmation,
         selected_arm=best['id'] if accepted else 'parent',selected_checkpoint=best['selected_checkpoint'] if accepted else str(parent.relative_to(ROOT)),
         hidden_accuracy_target=.9,hidden_target_verified=False,platform_hidden_latest_accuracy=.800655,
         sealed_scored=False,source_only_fit=True))
    print('A COMPLETE',best['id'] if accepted else 'parent retained',flush=True)


def c_run():
    key='C';folder=OUT/key;parent=parent_path(key);m=app.backend(key).load(parent)
    source,_,sp=dataset(key,'train',m);val,rows,vp=dataset(key,'validation',m)
    assert not set(source['groups']) & set(val['groups'])
    subsets=np.array([r['meta']['source_subset'] for r in rows]);base=regression(key,m,val)
    import importlib
    engine=importlib.import_module(app.PACKAGES[key]+'.engine')
    p=dict(engine.COMMON,features=m.meta['feature_transform'],hidden=m.meta['hidden'],learning_rate=.0001,
           l2=.00003,noise=.01,dropout=.01,condition_balance_power=0.,rng_streams=1,augmentation_seed=808,
           saturation_weight=.0005,max_epochs=32,min_epochs=12,patience=8,strategy='v22_condition_continue')
    configs=[dict(id='C0-mse',plan=dict(p)),
             dict(id='C1-huber60',plan=dict(p,asymmetric_huber_cycles=60.,asymmetric_over_weight=1.25)),
             dict(id='C2-huber30',plan=dict(p,asymmetric_huber_cycles=30.,asymmetric_over_weight=1.5)),
             dict(id='C3-balanced-huber',plan=dict(p,asymmetric_huber_cycles=60.,asymmetric_over_weight=1.25,condition_balance_power=.25))]
    protocol=dict(parent_sha256=sha(parent),configs=configs,seeds=[42,43,44],
         selection='RMSE improves >=.001, MAE and original NASA sum do not worsen vs same parent. Rank RMSE; confirm best arm on three seeds. Fixed seed42 representative only if all seeds pass.',
         data_sha256={str(p.relative_to(ROOT)):sha(p) for p in [sp,vp]},source_rows=len(source['y']),validation_rows=len(val['y']),
         source_only_fit=True,group_disjoint=True,hidden_data_read=False)
    if (folder/'protocol.json').exists():assert read(folder/'protocol.json')==protocol
    else:save(folder/'protocol.json',protocol)
    save(folder/'parent.json',base)
    def run(cfg,seed):
        dest=folder/f"{cfg['id']}-seed{seed}"
        if (dest/'summary.json').exists():return read(dest/'summary.json')
        cp,r=stage(key,parent,source,val,dict(cfg['plan'],training_seed=seed),dest)
        model=app.backend(key).load(cp);scores=regression(key,model,val)
        by_subset={s:regression(key,model,slice_data(val,subsets==s)) for s in sorted(set(subsets))}
        # Operating conditions are source-fitted; no unit ID enters prediction.
        from harness_c_v6.worker import distances
        state=model.meta['condition_state'];z=(val['x'][:,state['setting_indices']]-state['setting_mean'])/state['setting_scale']
        labels=distances(z,np.asarray(state['centers'])).argmin(1)
        by_condition={str(c):regression(key,model,slice_data(val,labels==c))['overall'] for c in np.unique(labels)}
        result=dict(id=cfg['id'],seed=seed,metrics=scores,by_subset=by_subset,by_condition=by_condition,
                    training=r,selected_checkpoint=str(cp.relative_to(ROOT)),sha256=sha(cp),passed=bool(r['best_epoch']))
        save(dest/'summary.json',result)
        print('C',cfg['id'],seed,scores['overall'],'pass',result['passed'],flush=True)
        return result
    screen=[run(c,42) for c in configs];eligible=[r for r in screen if r['passed']]
    best=min(eligible,key=lambda r:r['metrics']['overall']['rmse']) if eligible else None
    confirmation=[]
    if best:
        cfg=next(c for c in configs if c['id']==best['id']);confirmation=[best]+[run(cfg,s) for s in [43,44]]
    accepted=bool(confirmation) and all(r['passed'] for r in confirmation)
    save(folder/'comparison.json',dict(parent=base,screen=screen,confirmation=confirmation,
         selected_arm=best['id'] if accepted else 'parent',selected_checkpoint=best['selected_checkpoint'] if accepted else str(parent.relative_to(ROOT)),hidden_scores_available=False))
    print('C COMPLETE',best['id'] if accepted else 'parent retained',flush=True)

if __name__=='__main__':{'A':a_run,'C':c_run}[sys.argv[1]]()
