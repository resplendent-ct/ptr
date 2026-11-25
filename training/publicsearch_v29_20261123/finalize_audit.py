"""Read-only checks over finished trials, then export compact audit evidence."""
import argparse,json,hashlib,platform,sys
from pathlib import Path
from dataclasses import asdict
from importlib.metadata import version


def read(p):return json.loads(p.read_text(encoding='utf-8'))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--workspace',required=True,type=Path);args=parser.parse_args()
    root=args.workspace.resolve();repo=Path(__file__).resolve().parents[2];out=root/'runs/harness/a-domain-v29'
    summary=read(out/'A/final-summary.json');assert summary['passed']
    parent=root/'runs/harness/a-generalization-v28/A/screen-source_pairs_joint_early-42/checkpoint.npz'
    assert digest(parent)==read(out/'protocol.json')['parent_sha256']
    assert digest(Path(summary['selected_checkpoint']))==summary['selected_sha256']
    rows=[]
    for f in sorted((out/'A').glob('*/result.json')):
        r=read(f);q=read(f.parent/'tracking/swanlab-submission.json');p=read(f.parent/'tracking/swanlab-payload.json')
        assert r['search_complete'] and r['reload_and_order_verified'] and r['optimizer_preserved']
        assert r['migration_max_delta']==0 and r['identity']['parent_sha256']==digest(parent)
        assert all(t['update']['steps_after']>t['update']['steps_before'] and t['update']['inherited_parameter_tensors_changed'] for t in r['trace'])
        assert q['status']=='VERIFIED' and q['verified_metric_count']==60 and p['config']['profile']=='A-Harness'
        assert q['payload_sha256']=='sha256:'+digest(f.parent/'tracking/swanlab-payload.json')
        if r['best_epoch']:
            assert r['selected_view']['allowed']
            assert all(r['selected'][k]>=r['parent'][k]-1e-12 for k in ('accuracy','macro_f1'))
            for case,m in r['selected_view']['robustness'].items():
                assert all(m[k]>=r['selected_view']['robustness_reference'][case][k]-1e-12 for k in m)
        if r['name'].startswith('schedule-'):
            ramps=r['executed_ramp_states'];advancing=r['identity']['plan']['advance_ramp_branches']
            for name,before in ramps['before'].items():
                if name not in advancing:assert ramps['after'][name]==before
                else:assert ramps['after'][name]['steps']>before['steps']
        rows.append(dict(name=r['name'],epochs=r['epochs'],best_epoch=r['best_epoch'],url=q['url'],
                         verified_metric_count=q['verified_metric_count'],verified_points=q['verified_points']))
    assert len(rows)==9
    selected=[read(out/'A'/name/'result.json') for name in ('schedule-mature_pair_bank-42','schedule-confirm-mature_pair_bank-43','schedule-confirm-mature_pair_bank-44')]
    assert all(r['best_epoch']==2 for r in selected)
    assert len({r['selected_sha256'] for r in selected})==3
    from qwen_advisory import policy
    from host_support.quota import Ledger
    quota=Ledger(root/'runs/harness/qwen-live-budget/quota.json',policy()).snapshot()
    assert quota['calls']==5 and quota['verified_calls']==3 and quota['observed_total_tokens']==3188
    assert sum(e['round_key']=='qwen-a-v29:diagnostic' for e in quota['entries'])==1
    assert read(out/'qwen-status.json')['usage']['total_tokens']==339 and policy().stop_on_unknown_usage
    budget=dict(policy=asdict(policy()),snapshot=quota,original_shared_budget_cny=50,budget_reset=False,
                money_cost_known=False,remaining_balance_measured=False,default_unknown_usage_stop_restored=True)
    (out/'budget-final-audit.json').write_text(json.dumps(budget,indent=2)+'\n',encoding='utf-8')
    old=repo/'artifacts/contest-abc-publicsearch-v28';new=repo/'artifacts/contest-abc-publicsearch-v29'
    sources={p.relative_to(new).as_posix():digest(p) for p in new.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
    changed=[name for name,sha in sources.items() if not (old/name).exists() or digest(old/name)!=sha]
    assert sorted(changed)==sorted(['README.md','contest_submission.py','fusion_training.py','gas_source_views.py'])
    result=dict(passed=True,completed_trials=len(rows),epochs=sum(r['epochs'] for r in rows),cloud_verified=len(rows),
                verified_points=sum(r['verified_points'] for r in rows),trials=rows,
                parent_unchanged=True,three_seed_selected_hashes_distinct=True,real_updates_verified=True,
                optimizer_scalers_preserved=True,migration_max_delta=0,only_named_ramps_advanced=True,
                runtime_files_changed=changed,other_runtime_files_including_B_C_and_SDK_unchanged=True,
                python=platform.python_version(),packages={n:version(n) for n in ('numpy','scipy','scikit-learn','flaml','swanlab','httpx')},
                hidden_test_verified=False,platform_submission=False,production_registry_promoted=False)
    (out/'final-audit.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    (out/'final-source-manifest.json').write_text(json.dumps(sources,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('trials','packages')},indent=2))


if __name__=='__main__':main()
