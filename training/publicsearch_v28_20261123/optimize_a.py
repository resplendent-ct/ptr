"""Predeclared mechanism ablation and three-seed confirmation, never Batch10."""
import argparse
from pathlib import Path
import run as s


def cfo_feedback(config, loss, seconds):
    # FLAML consumes the nested config in one path and flattened keys when it
    # creates a local-search thread from the best initial candidate.
    return dict(config=config, loss=loss, time_total_s=seconds, **{'config/route':config['route']})


def main():
    p=s.argparse.ArgumentParser();p.add_argument('--workspace',type=Path,required=True)
    a=p.parse_args();root=a.workspace.resolve();out=root/'runs/harness/a-generalization-v28'
    parent=root/'runs/harness/integrated-v27-configured/A/early-checkpoint-42/checkpoint.npz'
    assert s.sha(parent)=='f9553ecb5b45f08d29e4027625979969ef2c2171bbf0a700206748b139696e36'
    model=s.app.backend('A').load(parent);ds,evidence=s.data(root,'A',model,source=True)
    plans=s.app.plans_for('A',model,ds['train'])
    names=['source_pairs_joint_early','source_pairs_isolated_early','conditional_drift_isolated_early']
    assert set(plans)==set(names)
    protocol=dict(version=28,parent_sha256=s.sha(parent),plans=plans,data=evidence,
        source='GitHub v26 curriculum continued from verified Windows v27 checkpoint; Mac chat not read',
        profile='A-Harness',screen_seed=42,confirmation_seeds=[43,44],
        selection='unchanged pooled accuracy/F1 guard, Batch2 guard and 0.5 mean + 0.5 worst batch F1; all three seeds must pass; choose seed42',
        min_selection_epoch=1,early_stop_patience=6,minimum_epochs=6,maximum_epochs=16,
        planner='FLAML CFO bounded categorical comparison, all three predeclared mechanisms measured',
        qwen_role='one budgeted diagnostic advisory if authorized; never changes gates or fits weights',
        actual_model_calls_scope='see qwen-status.json; no per-trial model calls',
        hidden_access=False,batch10_for_selection=False,registry_promoted=False,
        train_metric_semantics='train excludes exact gas_pair references only, not full expert refits')
    if (out/'protocol.json').exists():assert s.read(out/'protocol.json')==protocol
    else:s.save(out/'protocol.json',protocol)
    from flaml import CFO,tune
    cfo=CFO(space={'route':tune.choice(names)},metric='loss',mode='min',seed=42,
            points_to_evaluate=[{'route':k} for k in names],low_cost_partial_config={'route':names[-1]},
            cat_hp_cost={'route':[2.,2.,1.]},cost_attr='time_total_s')
    trials=[];feedback=[]
    for n in range(len(names)):
        config=cfo.suggest(str(n));assert config and config['route'] not in [r['family'] for r in trials]
        family=config['route'];r=s.run_trial(root,out,'A',parent,ds,plans[family],f'screen-{family}-42',42)
        measured=cfo_feedback(config,-r['selected_view']['score'],r['wall_seconds'])
        cfo.on_trial_complete(str(n),measured);feedback.append(measured)
        trials.append(dict(family=family,result=r));s.save(out/'A/cfo-feedback.json',feedback)
    ranked=sorted(trials,key=lambda r:r['result']['selected_view']['score'],reverse=True)
    best=ranked[0];checks=[];passed=False
    if best['result']['best_epoch']>0:
        family=best['family']
        checks=[s.run_trial(root,out,'A',parent,ds,plans[family],f'confirm-{family}-{seed}',seed) for seed in (43,44)]
        passed=all(r['best_epoch']>0 and r['search_complete'] for r in checks)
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
    print('A V28 COMPLETE',passed,best['family'],flush=True)


if __name__=='__main__':main()
