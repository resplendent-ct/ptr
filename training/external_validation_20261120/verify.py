"""Validate labels, schema, device separation and distribution shift, without scoring models."""
from prepare import *
import sys
PKG=ROOT/'artifacts/contest-abc-historical-v13';sys.path[:0]=[str(PKG),str(PKG/'official-sdk')]
import contest_submission as app
report={}
for key,package in [('B','cpu-b-rul-20261110-v1'),('C','cpu-c-guide-20261110-v1')]:
 manifest=json.loads((OUT/key/'manifest.json').read_text());model=app.backend(key).load(ROOT/package/'checkpoint.npz')
 train=app.rows_data([json.loads(l) for l in (ROOT/package/'public/train.jsonl').read_text().splitlines()],model)
 low=train['x'].min(0);high=train['x'].max(0);parts={};all_ids=set();all_groups=set()
 for name,entry in manifest['splits'].items():
  path=ROOT/entry['path'];assert sha(path)==entry['sha256']
  rows=[json.loads(l) for l in path.read_text().splitlines()];data=app.rows_data(rows,model)
  ids=set(data['ids']);groups=set(data['groups']);assert not all_ids&ids and not all_groups&groups
  all_ids|=ids;all_groups|=groups
  assert len(rows)==entry['rows'] and np.isfinite(data['x']).all() and np.isfinite(data['y']).all() and np.all(data['y']>=0)
  for group in groups:
   indices=np.flatnonzero(data['groups']==group);targets=data['y'][indices]
   assert np.all(np.diff(targets)<=0) and targets[-1]==0
  shift=np.mean((data['x']<low-1e-9)|(data['x']>high+1e-9),axis=0)
  parts[name]=dict(rows=len(rows),devices=len(groups),feature_count=data['x'].shape[1],input_schema_exact=True,
    labels_nonnegative_and_monotone=True,whole_device_separation=True,
    features_outside_original_train_range=[dict(path=model.meta['paths'][i],fraction=float(shift[i]),external_min=float(data['x'][:,i].min()),external_max=float(data['x'][:,i].max()),source_min=float(low[i]),source_max=float(high[i])) for i in range(len(shift)) if shift[i]>.1])
 report[key]=parts
write(OUT/'verification.json',dict(passed=True,scored_model=False,results=report,
 caveat='Schema agreement does not imply an identical distribution. Out-of-range settings and window-length-dependent vibration statistics must be reported alongside later external scores.'))
print(json.dumps({k:{s:dict(rows=v['rows'],devices=v['devices'],feature_count=v['feature_count'],shifted_features=len(v['features_outside_original_train_range'])) for s,v in d.items()} for k,d in report.items()},indent=2))
