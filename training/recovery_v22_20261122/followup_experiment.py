"""Preregistered structural A probes and small-step C probes after no promotion."""
from ac_experiment import *


def a_run2():
    import math
    folder=OUT/'A-structural'
    parent=ROOT/'output/platform_margin_v21_20261121/replay/A/round-2/candidate/checkpoint.npz'
    m=app.backend('A').load(parent);source,_,sp=dataset('A','train',m);old,_,op=dataset('A','validation',m)
    npth=ROOT/'data/local-temporal-validation-20261121/validation.jsonl'
    rows=[json.loads(s) for s in npth.read_text().splitlines() if s.strip()];new=app.rows_data(rows,m);batches=np.array([r['meta']['source_batch'] for r in rows])
    incumbent=app.backend('A').load(parent_path('A'));baseline=a_evaluate(incumbent,old,new,batches)
    configs=[dict(id='A0-control',spec={}),dict(id='A1-C1',spec={'static_C':1.}),
             dict(id='A2-C100',spec={'static_C':100.}),dict(id='A3-smooth',spec={'static_gamma_scale':.25}),
             dict(id='A4-local',spec={'static_gamma_scale':4.}),dict(id='A5-shrink',spec={'static_shrink':.3}),
             dict(id='A6-dynamic',spec={'weights':[.15,.35,.5]}),dict(id='A7-static',spec={'weights':[.15,.7,.15]})]
    protocol=dict(configs=configs,epochs=64,parent_sha256=sha(parent),incumbent_sha256=sha(parent_path('A')),
                  source_only='Batch1 fits all feature maps, margins and gradients',development='Batch2 and reused Batch3-6; fixed endpoint, no epoch selection',
                  selection='Temporal accuracy strictly improves over incumbent; old accuracy and old/temporal Macro-F1 nonregressing. Top feasible arm confirmed on seeds42/43/44. Fixed seed42 representative.',
                  sealed_scored=False)
    if (folder/'protocol.json').exists():assert read(folder/'protocol.json')==protocol
    else:save(folder/'protocol.json',protocol)
    import fusion_training as fusion,gas_experts,gas_support_guard as guard,gas_margin_heads as margin,gas_pair
    def run(cfg,seed):
        dest=folder/f"{cfg['id']}-seed{seed}"
        if (dest/'summary.json').exists():return read(dest/'summary.json')
        dest.mkdir(parents=True,exist_ok=True);model=app.backend('A').load(parent);pred=model.predict(source['x'])
        gas_experts.initialize(model,source['x'],source['y'],dict(alpha=1.,ramp_epochs=8))
        guard.initialize(model,source['x'],source['y'],dict(cutoff_factor=.8,width=0.,shape_strength=.2,odds_weight=4.,evidence_cap=math.log(3.),ramp_epochs=8))
        spec=dict(weights=[.25,.5,.25],cutoff_factor=.8,width=0.,ramp_epochs=8);spec.update(cfg['spec'])
        margin.initialize(model,source['x'],source['y'],spec)
        np.testing.assert_array_equal(pred,model.predict(source['x']))
        model.meta['learning_rate']=.0001;model.meta['gas_pair']['preserve_strength']=True
        teacher=gas_pair.softmax(m.forward(m.normalized(source['x']))[1]);ex=fusion.expert_evidence(model,source['x'],source['y']);support=guard.source_support(model,source['x']);trace=[]
        for epoch in range(1,65):
            before=app.epoch_snapshot(model,m);loss,parts=fusion.fit_epoch(model,source['x'],source['y'],ex,training_seed=seed,teacher=teacher,anchor=1.,guard_support=support)
            trace.append(dict(epoch=epoch,loss=loss,update=app.require_epoch_update(model,before)))
        cp=dest/'endpoint.npz';model.save(cp);scores=a_evaluate(app.backend('A').load(cp),old,new,batches)
        passed=all(scores[s][k]>=baseline[s][k]-1e-12 for s in ['old','temporal'] for k in ['accuracy','macro_f1']) and scores['temporal']['accuracy']>baseline['temporal']['accuracy']+1e-12
        result=dict(id=cfg['id'],seed=seed,config=cfg,metrics=scores,passed=passed,trace=trace,
                    selected_checkpoint=str(cp.relative_to(ROOT)),sha256=sha(cp),migration_max_delta=0.,optimizer_preserved=True)
        save(dest/'summary.json',result);print('A STRUCTURE',cfg['id'],seed,{s:(scores[s]['accuracy'],scores[s]['macro_f1']) for s in ['old','temporal']},'pass',passed,flush=True)
        return result
    screen=[run(c,42) for c in configs];eligible=[r for r in screen if r['passed']];confirmation=[]
    best=max(eligible,key=lambda r:r['metrics']['temporal']['accuracy']) if eligible else None
    if best:
        cfg=next(c for c in configs if c['id']==best['id']);confirmation=[best]+[run(cfg,s) for s in [43,44]]
    accepted=bool(confirmation) and all(r['passed'] for r in confirmation)
    save(folder/'comparison.json',dict(parent=baseline,screen=screen,confirmation=confirmation,selected_arm=best['id'] if accepted else 'parent',
        selected_checkpoint=best['selected_checkpoint'] if accepted else str(parent_path('A').relative_to(ROOT)),hidden_target_verified=False,sealed_scored=False))
    print('A STRUCTURE COMPLETE',best['id'] if accepted else 'parent retained',flush=True)


def c_run2():
    key='C';folder=OUT/'C-small-step';parent=parent_path(key);m=app.backend(key).load(parent)
    source,_,_=dataset(key,'train',m);val,_,_=dataset(key,'validation',m);baseline=regression(key,m,val)
    p=read(OUT/'C/protocol.json')['configs'][0]['plan'];p.update(max_epochs=40,patience=16)
    configs=[dict(id='C4-small-mse',plan=dict(p,learning_rate=1e-5)),
             dict(id='C5-mild-asym',plan=dict(p,learning_rate=1e-5,asymmetric_huber_cycles=200.,asymmetric_over_weight=1.05)),
             dict(id='C6-mild-asym-clean',plan=dict(p,learning_rate=1e-5,noise=0.,dropout=0.,asymmetric_huber_cycles=200.,asymmetric_over_weight=1.1)),
             dict(id='C7-small-clean',plan=dict(p,learning_rate=2e-6,noise=0.,dropout=0.))]
    protocol=dict(configs=configs,parent_sha256=sha(parent),source_only_fit=True,selection='Same parent-relative RMSE/MAE/NASA guards; rank RMSE and confirm best arm on seeds42/43/44.')
    if (folder/'protocol.json').exists():assert read(folder/'protocol.json')==protocol
    else:save(folder/'protocol.json',protocol)
    def run(cfg,seed):
        dest=folder/f"{cfg['id']}-seed{seed}"
        if (dest/'summary.json').exists():return read(dest/'summary.json')
        cp,tr=stage(key,parent,source,val,dict(cfg['plan'],training_seed=seed),dest)
        result=dict(id=cfg['id'],seed=seed,metrics=regression(key,app.backend(key).load(cp),val),training=tr,
                    selected_checkpoint=str(cp.relative_to(ROOT)),sha256=sha(cp),passed=bool(tr['best_epoch']))
        save(dest/'summary.json',result);print('C SMALL',cfg['id'],seed,result['metrics']['overall'],'pass',result['passed'],flush=True)
        return result
    screen=[run(c,42) for c in configs];eligible=[r for r in screen if r['passed']];confirmation=[]
    best=min(eligible,key=lambda r:r['metrics']['overall']['rmse']) if eligible else None
    if best:
        cfg=next(c for c in configs if c['id']==best['id']);confirmation=[best]+[run(cfg,s) for s in [43,44]]
    accepted=bool(confirmation) and all(r['passed'] for r in confirmation)
    save(folder/'comparison.json',dict(parent=baseline,screen=screen,confirmation=confirmation,selected_arm=best['id'] if accepted else 'parent',
         selected_checkpoint=best['selected_checkpoint'] if accepted else str(parent.relative_to(ROOT)),hidden_scores_available=False))
    print('C SMALL COMPLETE',best['id'] if accepted else 'parent retained',flush=True)

if __name__=='__main__':{'A':a_run2,'C':c_run2}[sys.argv[1]]()
