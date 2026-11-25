"""Conditional second stage: isolate schedules after the augmentation screen."""
import argparse
from pathlib import Path
import run as s
from optimize_a import robust_selector,cfo_feedback


def main():
    p=argparse.ArgumentParser();p.add_argument('--workspace',type=Path,required=True);a=p.parse_args()
    root=a.workspace.resolve();out=root/'runs/harness/a-domain-v29'
    phase1=s.read(out/'A/summary.json')
    assert not phase1['passed'],'Scheduling follow-up is only authorized by the frozen failed-screen trigger'
    parent=Path(phase1['selected_checkpoint']);model=s.app.backend('A').load(parent)
    ds,data=s.data(root,'A',model,source=True);s.selector_for=robust_selector
    available=s.app.plans_for('A',model,ds['train']);names=['mature_pair_bank','mature_drift']
    plans={name:dict(available[name],allow_equal_clean_for_robustness=True) for name in names}
    protocol=dict(version=29,stage=2,trigger='phase1 three mechanisms and confirmations not selected',
        parent_sha256=s.sha(parent),plans=plans,data=data,seeds=[42,43,44],
        selection='exact same robust selector and clean/cumulative-Batch2/stress gates as phase1',
        maximum_new_trials=4,maximum_epochs=12,patience=6,minimum_epochs=6,
        qwen_additional_calls=0,uses_batch10=False,hidden_access=False,registry_promoted=False)
    path=out/'phase2-protocol.json'
    if path.exists():assert s.read(path)==protocol
    else:s.save(path,protocol)
    from flaml import CFO,tune
    cfo=CFO(space={'route':tune.choice(names)},metric='loss',mode='min',seed=42,
        points_to_evaluate=[{'route':n} for n in names],low_cost_partial_config={'route':names[0]},cost_attr='time_total_s')
    trials=[];feedback=[]
    for i in range(2):
        config=cfo.suggest(str(i));family=config['route']
        r=s.run_trial(root,out,'A',parent,ds,plans[family],f'schedule-{family}-42',42)
        f=cfo_feedback(config,-r['selected_view']['score'],r['wall_seconds']);cfo.on_trial_complete(str(i),f)
        feedback.append(f);trials.append((family,r));s.save(out/'A/schedule-cfo-feedback.json',feedback)
    family,best=max(trials,key=lambda v:v[1]['selected_view']['score'])
    confirmations=[];passed=False
    if best['best_epoch']:
        confirmations=[s.run_trial(root,out,'A',parent,ds,plans[family],f'schedule-confirm-{family}-{seed}',seed) for seed in (43,44)]
        passed=all(r['best_epoch']>0 and r['search_complete'] for r in confirmations)
    selected=best if passed else None
    s.save(out/'A/final-summary.json',dict(passed=passed,selected_family=family if passed else 'retain_v28',
        selected_checkpoint=selected['selected_checkpoint'] if selected else str(parent),
        selected_sha256=selected['selected_sha256'] if selected else s.sha(parent),
        selected_metrics=selected['selected'] if selected else s.app.measure('A',model,ds['validation']),
        parent_metrics=s.app.measure('A',model,ds['validation']),
        selected_view=selected['selected_view'] if selected else s.selector_for('A',model,ds)(model,s.app.measure('A',model,ds['validation'])),
        screen=[dict(family=n,selected=r['selected'],epoch=r['best_epoch'],score=r['selected_view']['score']) for n,r in trials],
        confirmations=[dict(name=r['name'],metrics=r['selected'],epoch=r['best_epoch'],sha256=r['selected_sha256']) for r in confirmations],
        hidden_test_verified=False,registry_promoted=False))
    print('SCHEDULE COMPLETE',passed,family,flush=True)


if __name__=='__main__':main()
