"""One diagnostic pass; never trains, calibrates, selects, or reads audit rows."""
from paper_study import *
EXT=ROOT/'data/external-validation-20261120'
DEST=ROOT/'output/external_validation_20261120/model-evaluation'
V12={'B':'output/continuation_a_v12_20261120/final-rounds/B/round-3/candidate/checkpoint.npz',
     'C':'output/continuation_a_v12_20261120/c-control/C/v12/candidate/checkpoint.npz'}
def freeze_evaluation():
 p=DEST/'frozen-models.json'
 if p.exists():raise FileExistsError('External evaluation roster already frozen')
 spec=json.loads((OUT/'preregistration.json').read_text());summary=json.loads((OUT/'summary.json').read_text())
 rows=[]
 for key in 'BC':
  paths=[('official_baseline',str(Path(PACK[key])/'checkpoint.npz')),('v12_final' if key=='B' else 'v12_contract_control_only',V12[key]),('v13_source_parent',PARENTS[key])]
  for job in spec['jobs']:
   if job['task']==key:paths.append((job['arm']+'-'+str(job['seed']),str((OUT/key/(job['arm']+'-'+str(job['seed']))/'checkpoint.npz').relative_to(ROOT))))
  for name,path in paths:rows.append(dict(task=key,name=name,path=path,sha256=digest(ROOT/path)))
 value=dict(frozen_at=datetime.now(timezone.utc).isoformat(),models=rows,study_preregistration_sha256=digest(OUT/'preregistration.json'),
  development_selection_frozen=summary,external_validation={k:digest(EXT/k/'validation.jsonl') for k in 'BC'},
  C_v12_note='Available v12 C checkpoint is a previous interface control, not an optimized full-source final. Do not treat it as historical C best.',
  audit_evaluated=False,selection_allowed=False,calibration_allowed=False)
 write(p,value);print('FROZEN',digest(p),flush=True)
def score():
 roster=json.loads((DEST/'frozen-models.json').read_text());result_file=DEST/'results.json'
 if result_file.exists():raise FileExistsError('External results already exist; do not reuse this holdout for tuning')
 results=[]
 for item in roster['models']:
  key=item['task'];path=ROOT/item['path'];assert digest(path)==item['sha256'];m=app.backend(key).load(path)
  file=EXT/key/'validation.jsonl';assert digest(file)==roster['external_validation'][key]
  d=app.rows_data([json.loads(l) for l in file.read_text().splitlines()],m);pred=m.predict(d['x']);error=pred-d['y']
  groups=[]
  for name in np.unique(d['groups']):
   ids=d['groups']==name;e=error[ids]
   groups.append(dict(device=name,rows=int(ids.sum()),rmse=float(np.sqrt(np.mean(e**2))),mae=float(np.mean(abs(e))),bias=float(e.mean())))
  metrics=dict(rmse=float(np.sqrt(np.mean(error**2))),mae=float(np.mean(abs(error))),bias=float(error.mean()),
   device_mean_rmse=float(np.mean([g['rmse'] for g in groups])),worst_device_rmse=max(g['rmse'] for g in groups))
  results.append(dict(**item,metrics=metrics,groups=groups,rows=len(pred)))
  print(json.dumps(dict(task=key,name=item['name'],metrics=metrics)),flush=True)
 write(result_file,dict(frozen_models_sha256=digest(DEST/'frozen-models.json'),results=results,audit_evaluated=False,
  source_training_performed=False,selection_performed=False,interpretation='Cross-device, cross-condition diagnostic. Domain shift and window length differences prevent attributing all error to overfitting.'))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('command',choices=['freeze','score']);a=p.parse_args()
 (freeze_evaluation if a.command=='freeze' else score)()
