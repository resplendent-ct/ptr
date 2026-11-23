"""Fixed seed confirmations; no further route search or hidden observations."""
import argparse
from pathlib import Path
import run as s

def main():
    p=argparse.ArgumentParser();p.add_argument('--workspace',type=Path,required=True);p.add_argument('--task',choices=['A','B','C'],required=True);a=p.parse_args()
    root=a.workspace.resolve();out=root/'runs/harness/integrated-v27-configured';key=a.task
    if key=='A':
        folder=out/key/'search-01-source_margin_ramp_earlystop'
        result=s.read(folder/'result.json');plan=result['identity']['plan'].copy();plan['min_selection_epoch']=1
        seeds=[42,43,44];name='early-checkpoint'
    else:
        folder=out/key/('bootstrap-06-source_spectral_mix' if key=='B' else 'bootstrap-02-source_compensation')
        result=s.read(folder/'result.json');plan=result['identity']['plan'].copy();seeds=[43,44];name='reference-confirm'
    parent=Path(result['parent_path']);model=s.app.backend(key).load(parent)
    ds,data=s.data(root,key,model,source=key=='A')
    spec=dict(parent_sha256=s.sha(parent),plan=plan,seeds=seeds,data=data,
              trigger='A earliest feasible validation checkpoint was before full ramp; require same guards in all three seeds' if key=='A' else 'Verify v26 terminal source branch with two further seeds; no registry promotion',
              scope='public development only; no hidden or Batch10 selection',
              promotion='All three seed42/43/44 runs must pass; always select seed42, never pick the luckiest seed')
    target=out/key/(name+'-protocol.json')
    if target.exists():assert s.read(target)==spec
    else:s.save(target,spec)
    rows=[]
    for seed in seeds:
        # Reference replay uses the original checked-in gate; search adds per-domain guards.
        prefix='bootstrap-reference-confirm' if key!='A' else 'early-checkpoint'
        r=s.run_trial(root,out,key,parent,ds,plan,f'{prefix}-{seed}',seed)
        rows.append(dict(name=r['name'],seed=seed,best_epoch=r['best_epoch'],metrics=r['selected'],selected_checkpoint=r['selected_checkpoint'],selected_sha256=r['selected_sha256']))
    all_rows=rows if key=='A' else [dict(name=result['name'],seed=42,best_epoch=result['best_epoch'],metrics=result['selected'],selected_checkpoint=result['selected_checkpoint'],selected_sha256=result['selected_sha256'])]+rows
    passed=all(r['best_epoch']>0 for r in all_rows)
    value=dict(task=key,passed=passed,rows=all_rows,hidden_test_verified=False,registry_promoted=False)
    if key=='A':value['recommended_checkpoint']=rows[0]['selected_checkpoint'] if passed else str(parent)
    s.save(out/key/(name+'-summary.json'),value)
    print('CONFIRMATIONS',key,'all_passed',passed,flush=True)

if __name__=='__main__':main()
