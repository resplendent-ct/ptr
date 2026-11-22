"""Bounded follow-up to the C=100 tradeoff: source-only damped continuation."""
from ac_experiment import *
import fusion_training as fusion,gas_pair,gas_support_guard as guard


def run():
    folder=OUT/'A-damped';parent=parent_path('A');m=app.backend('A').load(parent)
    source,_,_=dataset('A','train',m);old,_,_=dataset('A','validation',m)
    rows=[json.loads(s) for s in (ROOT/'data/local-temporal-validation-20261121/validation.jsonl').read_text().splitlines() if s.strip()]
    new=app.rows_data(rows,m);batches=np.array([r['meta']['source_batch'] for r in rows]);baseline=a_evaluate(m,old,new,batches)
    configs=[dict(id=f'C{c}-e{e}',C=c,epochs=e) for c in [20.,50.,100.] for e in [4,12]]
    proto=dict(configs=configs,parent_sha256=sha(parent),learning_rate=2e-6,anchor=5.,step_size=.05,
               selection='Fixed endpoints; old accuracy and both Macro-F1 nonregressing; temporal accuracy strictly improves. Confirm top arm on three seeds.',source_only_fit=True,sealed_scored=False)
    if (folder/'protocol.json').exists():assert read(folder/'protocol.json')==proto
    else:save(folder/'protocol.json',proto)
    ex=fusion.expert_evidence(m,source['x'],source['y']);support=guard.source_support(m,source['x']);teacher=gas_pair.softmax(m.forward(m.normalized(source['x']))[1])
    def one(cfg,seed):
        dest=folder/f"{cfg['id']}-seed{seed}"
        if (dest/'summary.json').exists():return read(dest/'summary.json')
        dest.mkdir(parents=True,exist_ok=True);model=app.backend('A').load(parent)
        model.meta['gas_margin_heads']['heads']['static']['C']=cfg['C'];model.meta['gas_margin_heads']['step_size']=.05
        model.meta['learning_rate']=2e-6;np.testing.assert_array_equal(model.predict(source['x']),m.predict(source['x']));trace=[]
        for epoch in range(1,cfg['epochs']+1):
            snap=app.epoch_snapshot(model,m);loss,_=fusion.fit_epoch(model,source['x'],source['y'],ex,training_seed=seed,teacher=teacher,anchor=5.,guard_support=support)
            trace.append(dict(epoch=epoch,loss=loss,update=app.require_epoch_update(model,snap)))
        cp=dest/'endpoint.npz';model.save(cp);scores=a_evaluate(app.backend('A').load(cp),old,new,batches)
        passed=all(scores[s][k]>=baseline[s][k]-1e-12 for s in ['old','temporal'] for k in ['accuracy','macro_f1']) and scores['temporal']['accuracy']>baseline['temporal']['accuracy']+1e-12
        result=dict(id=cfg['id'],seed=seed,config=cfg,trace=trace,metrics=scores,passed=passed,selected_checkpoint=str(cp.relative_to(ROOT)),sha256=sha(cp))
        save(dest/'summary.json',result);print('A DAMPED',cfg['id'],seed,{s:(scores[s]['accuracy'],scores[s]['macro_f1']) for s in ['old','temporal']},'pass',passed,flush=True);return result
    screen=[one(c,42) for c in configs];eligible=[r for r in screen if r['passed']];confirmation=[]
    best=max(eligible,key=lambda r:r['metrics']['temporal']['accuracy']) if eligible else None
    if best:
        cfg=next(c for c in configs if c['id']==best['id']);confirmation=[best]+[one(cfg,s) for s in [43,44]]
    accepted=bool(confirmation) and all(r['passed'] for r in confirmation)
    save(folder/'comparison.json',dict(parent=baseline,screen=screen,confirmation=confirmation,selected_arm=best['id'] if accepted else 'parent',
        selected_checkpoint=best['selected_checkpoint'] if accepted else str(parent.relative_to(ROOT)),hidden_target_verified=False,sealed_scored=False))
    runtime_cfg=next(c for c in configs if c['id']=='C50.0-e12')
    save(folder/'runtime-confirmation-protocol.json',dict(config=runtime_cfg,seeds=[42,43,44],
        reason='C100-e4 ties the old public metrics and cannot be promoted by the runtime; confirm C50-e12, which also improves public Macro-F1.',
        independent_new_test=False))
    checked=[one(runtime_cfg,s) for s in [42,43,44]]
    save(folder/'runtime-confirmation.json',dict(results=checked,passed=all(r['passed'] for r in checked)))
    print('A DAMPED COMPLETE',best['id'] if accepted else 'parent retained',flush=True)

if __name__=='__main__':run()
