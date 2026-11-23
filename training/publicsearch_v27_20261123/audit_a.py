"""One post-freeze Batch10 diagnostic; never feeds back to route selection."""
import argparse,zipfile
from pathlib import Path
import run as s

def main():
    p=argparse.ArgumentParser();p.add_argument('--workspace',type=Path,required=True);a=p.parse_args();root=a.workspace.resolve()
    out=root/'runs/harness/integrated-v27-configured/A';summary=s.read(out/'early-checkpoint-summary.json')
    assert summary['passed']
    source=s.read(out/'early-checkpoint-protocol.json')
    parent=Path(s.read(out/'search-01-source_margin_ramp_earlystop/result.json')['parent_path'])
    selected=Path(summary['recommended_checkpoint'])
    with zipfile.ZipFile(root/'runs/harness/integrated-v27/data/uci224-source-retry.zip') as z:
        rows=[line.split() for line in z.read('Dataset/batch10.dat').decode().splitlines()]
    d=dict(x=s.np.asarray([[float(t.split(':')[1]) for t in r[1:]] for r in rows]),y=s.np.asarray([int(r[0])-1 for r in rows]))
    models={name:s.app.backend('A').load(path) for name,path in [('before',parent),('after',selected)]}
    result=dict(scope='Batch10 previously reused by upstream development; excluded from this run selection; not independent or hidden',
                used_for_selection=False,frozen_seed42_sha256=s.sha(selected),rows=len(rows),
                metrics={name:s.app.measure('A',m,d) for name,m in models.items()},
                seed_hashes={str(r['seed']):r['selected_sha256'] for r in summary['rows']})
    assert len(set(result['seed_hashes'].values()))==3,'Repeated seeds did not produce distinct checkpoints'
    s.save(out/'frozen-development-audit.json',result);print(result,flush=True)

if __name__=='__main__':main()
