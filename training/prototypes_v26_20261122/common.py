import os
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_key] = '1'
import copy, hashlib, json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT/'artifacts/contest-abc-prototypes-v26'
OUT = ROOT/'output/prototypes_v26_20261122'
sys.path[:0] = [str(PKG), str(PKG/'official-sdk')]
import contest_submission as app


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    app.write_json(path, value)


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dataset(key, split, model):
    pack = {'A':'cpu-a-guide-20261110-v1', 'B':'cpu-b-rul-20261110-v1', 'C':'cpu-c-guide-20261110-v1'}[key]
    path = ROOT/pack/'public'/f'{split}.jsonl'
    with path.open() as source:
        rows = [json.loads(line) for line in source if line.strip()]
    return app.rows_data(rows, model), rows, path


def regression(key, model, data):
    pred = model.predict(data['x']); y = data['y']; err = pred-y
    def metrics(mask):
        e = err[mask]
        result = dict(rows=int(mask.sum()), rmse=float(np.sqrt(np.mean(e**2))), mae=float(np.mean(abs(e))),
                      bias=float(e.mean()), p95_abs=float(np.quantile(abs(e), .95)), max_over=float(max(0., e.max())))
        if key == 'C':
            from selection_rules import nasa_score
            result['nasa_score'] = nasa_score(pred[mask], y[mask])
        return result
    groups = {str(g):metrics(data['groups']==g) for g in np.unique(data['groups'])} if data.get('group_membership_known') else {}
    result = dict(overall=metrics(np.ones(len(y), dtype=bool)), life_ranges=app.policy.regression_ranges(pred,y), by_group=groups)
    if groups:
        result['macro_group_rmse'] = float(np.mean([v['rmse'] for v in groups.values()]))
        result['macro_group_mae'] = float(np.mean([v['mae'] for v in groups.values()]))
    return result


def stage(key, parent_path, train, validation, plan, folder):
    if (folder/'result.json').exists():
        result=read(folder/'result.json')
        assert sha(parent_path)==result['parent_sha256'] and plan==result['plan']
        return ROOT/result['selected_checkpoint'], result
    folder.mkdir(parents=True,exist_ok=True)
    model=app.backend(key).load(parent_path)
    result=app.execute(key,model,train,validation,plan,folder,3600.)
    selected=folder/'checkpoint.npz' if result['best_epoch'] else parent_path
    result.update(plan=plan,parent_sha256=sha(parent_path),selected_checkpoint=str(selected.relative_to(ROOT)),selected_sha256=sha(selected))
    save(folder/'result.json',result)
    print(key,folder.name,'epochs',result['epochs'],'selected',result['best_epoch'],result['selected'],flush=True)
    return selected,result
