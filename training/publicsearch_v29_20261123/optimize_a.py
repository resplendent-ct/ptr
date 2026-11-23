"""Predeclared mechanism ablation and three-seed confirmation, never Batch10."""
import argparse
from pathlib import Path
import run as s
_original_selector=s.selector_for


def cfo_feedback(config, loss, seconds):
    # FLAML consumes the nested config in one path and flattened keys when it
    # creates a local-search thread from the best initial candidate.
    return dict(config=config, loss=loss, time_total_s=seconds, **{'config/route':config['route']})


def robust_selector(key,parent,ds):
    base=_original_selector(key,parent,ds)
    if key!='A':return base
    v=ds['validation'];source_median=s.np.median(ds['train']['x'],axis=0).reshape(16,8)
    perturbed={}
    for name,gain in [('sensor_gain_low',.9),('sensor_gain_high',1.1)]:
        x=v['x'].reshape(-1,16,8).copy();x[:,:,0]*=gain;x[:,:,2:]*=gain
        perturbed[name]=dict(v,x=x.reshape(-1,128))
    x=v['x'].reshape(-1,16,8).copy();x[:,0,:]=source_median[0]
    perturbed['sensor0_source_median']=dict(v,x=x.reshape(-1,128))
    reference={name:s.app.measure('A',parent,d) for name,d in perturbed.items()}
    initial=s.app.measure('A',parent,v);domain_reference=base(parent,initial)['score']
    original_old_accuracy=.977491961414791;original_old_f1=.9221279728672599
    def select(model,overall):
        result=base(model,overall);domain_score=result['score']
        stress={name:s.app.measure('A',model,d) for name,d in perturbed.items()}
        allowed=all(stress[name][metric]>=reference[name][metric]-1e-12
                    for name in stress for metric in ('accuracy','macro_f1'))
        old=result['by_group']['batch2']
        result['allowed']=bool(result['allowed'] and allowed and domain_score>=domain_reference-1e-12
            and old['accuracy']>=original_old_accuracy-.002 and old['macro_f1']>=original_old_f1-.003)
        result['score']=.5*domain_score+.5*float(s.np.mean([m['macro_f1'] for m in stress.values()]))
        result.update(domain_score=domain_score,robustness=stress,robustness_reference=reference,
                      synthetic_stress_is_not_hidden=True)
        return result
    return select


def main():
    p=s.argparse.ArgumentParser();p.add_argument('--workspace',type=Path,required=True)
    a=p.parse_args();root=a.workspace.resolve();out=root/'runs/harness/a-domain-v29'
    parent=root/'runs/harness/a-generalization-v28/A/screen-source_pairs_joint_early-42/checkpoint.npz'
    assert s.sha(parent)=='961f3d0dc106a871f9ef50bf7204d69afe48c3fad2be0fdda09f9310e288d4d3'
    model=s.app.backend('A').load(parent);ds,evidence=s.data(root,'A',model,source=True)
    s.selector_for=robust_selector
    plans=s.app.plans_for('A',model,ds['train'])
    for plan in plans.values():plan['allow_equal_clean_for_robustness']=True
    names=['source_style_mix','hold_clean','sensor_dropout']
    qwen=s.read(out/'qwen-status.json')
    assert qwen['status']=='verified_advisory' and qwen['decision']['preferred_family']==names[0]
    assert set(names)<=set(plans)
    plans={name:plans[name] for name in names}
    protocol=dict(version=29,parent_sha256=s.sha(parent),plans=plans,data=evidence,
        source='GitHub main 00b1c46 including v28; continue verified v28 A checkpoint; Mac chat not read',
        profile='A-Harness',screen_seed=42,confirmation_seeds=[43,44],
        selection='pooled accuracy/F1 nonregression, original cumulative Batch2 guard, nonregressing mean/worst domain F1 and all synthetic stress metrics; rank half domain score plus half stress mean F1; equal clean allowed only with strictly higher combined score; all seeds pass; choose seed42',
        min_selection_epoch=1,early_stop_patience=6,minimum_epochs=6,maximum_epochs=18,
        planner='FLAML CFO bounded categorical comparison, all three predeclared mechanisms measured',
        qwen_role='verified one-call advisory orders style-first frozen comparison; never changes gates or fits weights',qwen_call_id=qwen['call_id'],qwen_usage=qwen['usage'],
        actual_model_calls_scope='see qwen-status.json; no per-trial model calls',
        hidden_access=False,batch10_for_selection=False,registry_promoted=False,
        train_metric_semantics='train excludes exact gas_pair references only, not full expert refits')
    if (out/'protocol.json').exists():assert s.read(out/'protocol.json')==protocol
    else:s.save(out/'protocol.json',protocol)
    from flaml import CFO,tune
    cfo=CFO(space={'route':tune.choice(names)},metric='loss',mode='min',seed=42,
            points_to_evaluate=[{'route':k} for k in names],low_cost_partial_config={'route':names[-1]},
            cat_hp_cost={'route':[2.,1.,2.]},cost_attr='time_total_s')
    trials=[];feedback=[]
    for n in range(len(names)):
        config=cfo.suggest(str(n));assert config and config['route'] not in [r['family'] for r in trials]
        family=config['route'];r=s.run_trial(root,out,'A',parent,ds,plans[family],f'screen-{family}-42',42)
        measured=cfo_feedback(config,-r['selected_view']['score'],r['wall_seconds'])
        cfo.on_trial_complete(str(n),measured);feedback.append(measured)
        trials.append(dict(family=family,result=r));s.save(out/'A/cfo-feedback.json',feedback)
    ranked=sorted(trials,key=lambda r:r['result']['selected_view']['score'],reverse=True)
    best=ranked[0];checks=[];passed=False
    family=best['family'] if best['result']['best_epoch']>0 else qwen['decision']['preferred_family']
    # Also confirm a rejected mechanism so seed dependence is measured honestly.
    checks=[s.run_trial(root,out,'A',parent,ds,plans[family],f'confirm-{family}-{seed}',seed) for seed in (43,44)]
    passed=best['result']['best_epoch']>0 and all(r['best_epoch']>0 and r['search_complete'] for r in checks)
    final=best['result'] if passed else None
    s.save(out/'A/summary.json',dict(passed=passed,selected_family=best['family'] if passed else 'retain_parent',
        selected_checkpoint=final['selected_checkpoint'] if final else str(parent),
        selected_sha256=final['selected_sha256'] if final else s.sha(parent),
        selected_metrics=final['selected'] if final else s.app.measure('A',model,ds['validation']),
        parent_metrics=s.app.measure('A',model,ds['validation']),
        selected_view=final['selected_view'] if final else s.selector_for('A',model,ds)(model,s.app.measure('A',model,ds['validation'])),
        screen=[dict(family=t['family'],metrics=t['result']['selected'],epoch=t['result']['best_epoch'],score=t['result']['selected_view']['score']) for t in trials],
        confirmations=[dict(name=r['name'],metrics=r['selected'],epoch=r['best_epoch'],sha256=r['selected_sha256']) for r in checks],
        hidden_test_verified=False,registry_promoted=False))
    print('A V29 COMPLETE',passed,best['family'],flush=True)


if __name__=='__main__':main()
