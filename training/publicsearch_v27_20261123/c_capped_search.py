"""Cost-capped follow-up after the complete v26 C core reconstruction."""
import argparse,copy
from pathlib import Path
import run as s
from flaml import CFO,tune

def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument('--workspace',type=Path,required=True);a=p.parse_args(argv);root=a.workspace.resolve()
    out=root/'runs/harness/integrated-v27-configured';folder=out/'C'
    reference=s.read(folder/'bootstrap-02-source_compensation/result.json');parent=Path(reference['selected_checkpoint'])
    model=s.app.backend('C').load(parent);ds,data=s.data(root,'C',model)
    original=s.app.plans_for('C',model,ds['train'])
    plans={name:dict(original[name],fixed_endpoint=False,max_epochs=12,min_epochs=6,patience=6)
           for name in ('source_compensation','late_penalty','clean_polish')}
    protocol=dict(parent_sha256=s.sha(parent),plans=plans,data=data,seed=42,
                  budget='3 trials, at most12 epochs each, patience6 after minimum6, 1800 seconds epoch-loop cap',
                  selection='RMSE improves, MAE/NASA do not regress; confirmations43/44 required for an experimental promotion',
                  reason='resource-allocation.json supersedes unused extra bootstrap/search budgets only')
    f=folder/'capped-search-protocol.json'
    if f.exists():assert s.read(f)==protocol
    else:s.save(f,protocol)
    names=list(plans);planner=CFO(space={'route':tune.choice(names)},metric='loss',mode='min',seed=42,
        points_to_evaluate=[{'route':name} for name in names],cost_attr='time_total_s')
    rows=[];feedback=[]
    for index in range(3):
        cfg=planner.suggest(str(index));assert cfg and cfg['route'] not in [v['config']['route'] for v in feedback]
        family=cfg['route'];r=s.run_trial(root,out,'C',parent,ds,plans[family],f'capped-{index+1:02d}-{family}',42)
        measured=dict(config=cfg,loss=-r['selected_view']['score'],time_total_s=r['wall_seconds']);planner.on_trial_complete(str(index),measured)
        rows.append(r);feedback.append(measured);s.save(folder/'capped-cfo-feedback.json',feedback)
    winner=min(rows,key=lambda r:r['selected']['rmse']);confirm=[];selected=parent
    if winner['best_epoch']:
        for seed in (43,44):confirm.append(s.run_trial(root,out,'C',parent,ds,winner['identity']['plan'],f'capped-confirm-{seed}',seed))
        if all(r['best_epoch'] for r in confirm):selected=Path(winner['selected_checkpoint'])
    s.save(folder/'summary.json',dict(task='C',profile='C-Harness',selected_checkpoint=str(selected),selected_sha256=s.sha(selected),
        selected_metrics=s.app.measure('C',s.app.backend('C').load(selected),ds['validation']),search_promoted=selected!=parent,
        search=[dict(name=r['name'],best_epoch=r['best_epoch'],metrics=r['selected']) for r in rows],
        confirmations=[dict(name=r['name'],best_epoch=r['best_epoch'],metrics=r['selected']) for r in confirm],
        actual_model_calls=0,hidden_test_verified=False,registry_promoted=False))
    print('C CAPPED SEARCH COMPLETE',selected!=parent,flush=True)
    return folder

if __name__=='__main__':
    from evaluation_cache import frozen_compensation_cache
    with frozen_compensation_cache() as cache_stats:
        folder=main()
        s.save(folder/'evaluation-cache.json',dict(**cache_stats,scope='local research only; exact frozen-head outputs; no labels; not serialized'))
        print('EXACT RESEARCH CACHE',cache_stats,flush=True)
