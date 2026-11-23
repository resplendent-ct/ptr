"""Complete the already-declared v26 pair-bank stage once margin becomes eligible."""
import argparse
from pathlib import Path
import run as s

def main():
    p=argparse.ArgumentParser();p.add_argument('--workspace',type=Path,required=True);a=p.parse_args();root=a.workspace.resolve()
    out=root/'runs/harness/integrated-v27-configured';folder=out/'A'
    accepted=s.read(folder/'early-checkpoint-summary.json');assert accepted['passed']
    parent=Path(accepted['recommended_checkpoint']);model=s.app.backend('A').load(parent)
    ds,evidence=s.data(root,'A',model,source=True)
    plan=s.app.plans_for('A',model,ds['train'])['source_gas_pairs']
    protocol=dict(parent_sha256=s.sha(parent),plan=plan,seeds=[42,43,44],data=evidence,
                  reason='Previously specified v26 source_gas_pairs structural stage is now reachable after confirmed margin migration',
                  selection='pooled nonregression and mean/worst batch F1 with Batch2 guard, all three seeds pass, choose seed42',
                  uses_batch10=False,hidden_access=False,registry_promoted=False)
    path=folder/'pairbank-completion-protocol.json'
    if path.exists():assert s.read(path)==protocol
    else:s.save(path,protocol)
    rows=[]
    for seed in protocol['seeds']:
        r=s.run_trial(root,out,'A',parent,ds,plan,f'v26-pairbank-completion-{seed}',seed)
        rows.append(dict(name=r['name'],seed=seed,best_epoch=r['best_epoch'],metrics=r['selected'],
                         selected_checkpoint=r['selected_checkpoint'],selected_sha256=r['selected_sha256']))
    passed=all(r['best_epoch']>0 for r in rows)
    s.save(folder/'pairbank-completion-summary.json',dict(passed=passed,rows=rows,
        recommended_checkpoint=rows[0]['selected_checkpoint'] if passed else str(parent),
        hidden_test_verified=False,registry_promoted=False))
    print('A PAIRBANK COMPLETE',passed,rows[0]['metrics'],flush=True)

if __name__=='__main__':main()
