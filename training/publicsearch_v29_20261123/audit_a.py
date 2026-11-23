"""Post-freeze development diagnostic. Results never reopen the frozen search."""
import argparse,zipfile
from pathlib import Path
import run as s


def main():
    p=argparse.ArgumentParser();p.add_argument('--workspace',type=Path,required=True);a=p.parse_args()
    root=a.workspace.resolve();out=root/'runs/harness/a-domain-v29'
    summary_path=out/'A/final-summary.json'
    summary=s.read(summary_path);assert summary['passed']
    protocol=s.read(out/'protocol.json');summary_hash=s.sha(summary_path)
    selected=Path(summary['selected_checkpoint'])
    parent=root/'runs/harness/a-generalization-v28/A/screen-source_pairs_joint_early-42/checkpoint.npz'
    assert s.sha(parent)==protocol['parent_sha256'] and s.sha(selected)==summary['selected_sha256']
    saved=out/'A/frozen-development-audit.json'
    if saved.exists():
        existing=s.read(saved)
        assert existing['frozen_summary_sha256']==summary_hash and existing['frozen_checkpoint_sha256']==s.sha(selected)
        print('CACHED AUDIT',existing['metrics'],flush=True);return
    with zipfile.ZipFile(root/'runs/harness/integrated-v27/data/uci224-source-retry.zip') as z:
        rows=[line.split() for line in z.read('Dataset/batch10.dat').decode().splitlines()]
    data=dict(x=s.np.asarray([[float(t.split(':')[1]) for t in r[1:]] for r in rows]),
              y=s.np.asarray([int(r[0])-1 for r in rows]))
    metrics={};details={}
    for name,path in [('parent_v28',parent),('selected_v29',selected)]:
        model=s.app.backend('A').load(path);pred=model.predict(data['x'])
        metrics[name],per_class=s.cls(data['y'],pred)
        details[name]={c:{k:float(v[i]) for k,v in zip(('precision','recall','f1','support','predicted_count'),per_class)}
                       for i,c in enumerate(model.meta['classes'])}
    assert s.sha(summary_path)==summary_hash
    result=dict(scope='historically reused Batch10 development diagnostic, NOT independent or hidden',
                used_for_selection=False,rows=len(rows),frozen_summary_sha256=summary_hash,
                frozen_checkpoint_sha256=s.sha(selected),metrics=metrics,class_diagnostics=details,
                seed_limitation='42/43/44 vary inherited optimizer order; source tree and SVM fitting keep their inherited deterministic recipe',
                selection_metric_limitation='Per-domain macro F1 averages all six classes; absent classes contribute zero, as in the historical selector',
                original_hidden_report_verified=False)
    s.save(saved,result);print(result['metrics'],flush=True)


if __name__=='__main__':main()
