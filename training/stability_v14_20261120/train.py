"""Matched-objective continuation with frozen source partitions and L2-SP.

No external data or audit access. Group folds diagnose incremental stability:
the inherited parent already saw all official source training rows.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import argparse,copy,hashlib,importlib,json,math,sys,time
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'output/continuation_stability_v14_20261120';PKG=ROOT/'artifacts/contest-abc-stability-v14'
sys.path[:0]=[str(PKG),str(PKG/'official-sdk')]
import numpy as np
import contest_submission as app
import stability_training as stability
PACK={'A':'cpu-a-guide-20261110-v1','B':'cpu-b-rul-20261110-v1','C':'cpu-c-guide-20261110-v1'}
PARENTS={'A':'output/continuation_a_v12_20261120/final-rounds/A/round-8/candidate/checkpoint.npz',
 'B':'output/continuation_abc_v13_20261120/B-historical-training/wide_grouped/checkpoint.npz',
 'C':'output/continuation_abc_v13_20261120/C-source-replay/checkpoint.npz'}
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):p.parent.mkdir(parents=True,exist_ok=True);app.write_json(p,v)
def runtime():return {str(p.relative_to(PKG)):sha(p) for p in sorted(PKG.rglob('*.py')) if not p.name.startswith('test_') and '__pycache__' not in p.parts}
def rows(key,split):return [json.loads(l) for l in (ROOT/PACK[key]/'public'/(split+'.jsonl')).read_text().splitlines()]
def partition(key,source):
 assigned=np.empty(len(source),dtype=int)
 if key=='A':
  # Contiguous acquisition-index blocks within each class, not fake devices.
  for label in sorted({r['answer'] for r in source}):
   ids=sorted([i for i,r in enumerate(source) if r['answer']==label],key=lambda i:source[i]['meta']['source_index'])
   for fold,part in enumerate(np.array_split(ids,3)):assigned[part]=fold
 else:
  names=[r['meta']['bearing'] if key=='B' else json.dumps([r['meta']['source_subset'],r['meta']['unit']]) for r in source]
  strata={}
  for i,r in enumerate(source):
   condition=r['meta']['bearing'].split('_')[0] if key=='B' else r['meta']['source_subset']
   strata.setdefault(condition,set()).add(names[i])
  mapping={}
  for condition,devices in sorted(strata.items()):
   ordered=sorted(devices,key=lambda x:hashlib.sha256(('v14-source-fold|'+x).encode()).hexdigest())
   for i,g in enumerate(ordered):mapping[g]=i%3
  assigned=np.array([mapping[g] for g in names])
 return assigned
def base_plan(key,m):
 if key=='A':return dict(app.plans_for('A',m)['clean_polish'],learning_rate=.00002)
 source=ROOT/('output/continuation_abc_v13_20261120/B-historical-training/wide_grouped/result.json' if key=='B' else 'output/continuation_abc_v13_20261120/C-source-replay/result.json')
 p=read(source)['plan'];p.update(learning_rate=.0001 if key=='B' else .0002)
 if key=='C':p.update(vectorized_pairs=True,lr_decay_epochs=0,cosine_schedule=0,lr_end_ratio=1.)
 return p
def freeze():
 target=OUT/'preregistration.json'
 if target.exists():raise FileExistsError('Do not overwrite preregistration')
 plans={};parts={};jobs=[]
 for key in 'ABC':
  source=rows(key,'train');folds=partition(key,source);m=app.backend(key).load(ROOT/PARENTS[key]);plans[key]=base_plan(key,m)
  details=[]
  for fold in range(3):
   fit=np.flatnonzero(folds!=fold).tolist();held=np.flatnonzero(folds==fold).tolist()
   groups=lambda indices:sorted({source[i]['meta']['bearing'] if key=='B' else json.dumps([source[i]['meta']['source_subset'],source[i]['meta']['unit']]) for i in indices}) if key!='A' else None
   if key!='A':assert not set(groups(fit))&set(groups(held))
   details.append(dict(fold=fold,fit_indices=fit,held_indices=held,fit_groups=groups(fit),held_groups=groups(held),fit_rows=len(fit),held_rows=len(held)))
   for arm in ('matched','l2sp'):jobs.append(dict(id=f'{key}-source-{arm}-fold{fold}',task=key,phase='source',fold=fold,arm=arm,seed=42,epochs=64 if key=='B' else 32))
  parts[key]=details
 for key in 'ABC':
  for arm in ('matched','l2sp'):
   for seed in (42,43,44):jobs.append(dict(id=f'{key}-full-{arm}-seed{seed}',task=key,phase='full',arm=arm,seed=seed,epochs=128 if key=='B' else 64))
 reg=dict(version=1,frozen_at=datetime.now(timezone.utc).isoformat(),runtime=runtime(),driver_sha256=sha(Path(__file__)),
  parents={k:dict(path=p,sha256=sha(ROOT/p)) for k,p in PARENTS.items()},source_sha256={k:{s:sha(ROOT/PACK[k]/'public'/(s+'.jsonl')) for s in ('train','validation')} for k in 'ABC'},
  plans=plans,partitions=parts,jobs=jobs,l2sp_strength=.01,learning_rate='Cosine decay from fixed per-task rate to 10% over the fixed epoch budget; same schedule in both arms.',
  paper='https://proceedings.mlr.press/v80/li18a.html',method='Additional fixed-parent alpha/2 squared backbone penalty; all existing pair/auxiliary/dropout/saturation objectives unchanged between arms.',
  partition_limit='These source folds were seen by the inherited checkpoint. They test incremental forgetting/stability, not clean unseen-device generalization. A uses class-stratified acquisition blocks, not physical device groups.',
  selection='All jobs fixed before results. No old development validation access until every endpoint is frozen. Arm must improve source held-fold mean primary and preserve mean secondary vs parent, and improve in at least 2/3 folds. Full-source fixed seed42 must improve parent under primary+secondary guard; at least 2/3 seeds must improve parent; mean metrics must improve parent. If multiple arms qualify choose lowest source-held primary risk, never external scores. Otherwise retain parent.',
  external_validation_access=False,external_audit_access=False,paid_calls=0,platform_submit=False)
 write(target,reg);print(json.dumps(dict(jobs=len(jobs),total_epochs=sum(j['epochs'] for j in jobs),sha256=sha(target))),flush=True)
def metrics(key,m,d):
 value=app.measure(key,m,d)
 if key!='A':
  error=m.predict(d['x'])-d['y'];records=[]
  for g in np.unique(d['groups']):
   e=error[d['groups']==g];records.append(dict(group=g,rmse=float(np.sqrt(np.mean(e*e))),mae=float(np.mean(abs(e)))))
  value.update(device_mean_rmse=float(np.mean([r['rmse'] for r in records])),worst_device_rmse=max(r['rmse'] for r in records))
 return value
def run(phase):
 reg=read(OUT/'preregistration.json');assert runtime()==reg['runtime'];assert sha(Path(__file__))==reg['driver_sha256']
 for job in reg['jobs']:
  if job['phase']!=phase:continue
  folder=OUT/'jobs'/job['id'];file=folder/'result.json'
  if file.exists():continue
  folder.mkdir(parents=True,exist_ok=True);key=job['task'];parent_path=ROOT/PARENTS[key];assert sha(parent_path)==reg['parents'][key]['sha256']
  m=app.backend(key).load(parent_path);parent=copy.deepcopy(m);source=rows(key,'train');assert sha(ROOT/PACK[key]/'public/train.jsonl')==reg['source_sha256'][key]['train']
  held=None
  if phase=='source':
   part=reg['partitions'][key][job['fold']];fit=[source[i] for i in part['fit_indices']];held=app.rows_data([source[i] for i in part['held_indices']],m)
   if key!='A':assert not set(app.rows_data(fit,m)['groups'])&set(held['groups'])
  else:fit=source
  train=app.rows_data(fit,m);plan=copy.deepcopy(reg['plans'][key]);plan['training_seed']=job['seed']
  # Preserve the inherited representation, normalization, moments and counters.
  before=m.predict(train['x']);m.meta['augmentation_epoch_origin']=m.meta['epochs']
  if key=='A':
   if m.meta.get('gas_pair'):m.meta['gas_pair']['preserve_strength']=True
   for e in m.meta.get('gas_experts',{}).values():e['preserve_strength']=True
  if job['arm']=='l2sp':stability.initialize(m,reg['l2sp_strength'],sha(parent_path))
  assert np.array_equal(before,m.predict(train['x']))
  for g in ('params','first','second'):
   for name,v in getattr(parent,g).items():np.testing.assert_array_equal(v,getattr(m,g)[name])
  np.testing.assert_array_equal(m.mean,parent.mean);np.testing.assert_array_equal(m.scale,parent.scale)
  worker=importlib.import_module(app.PACKAGES[key]+'.worker') if key!='A' else None
  trace=[];start=time.monotonic()
  for epoch in range(1,job['epochs']+1):
   rate=reg['plans'][key]['learning_rate']*(.1+.9*.5*(1+math.cos(math.pi*(epoch-1)/max(1,job['epochs']-1))))
   plan['learning_rate']=rate;m.meta['learning_rate']=rate;previous=app.epoch_snapshot(m,parent)
   if key=='A':loss=m.fit(train['x'],train['y'],1,class_weights=plan['class_weights'],input_dropout=plan['input_dropout'],training_seed=job['seed'])[0];objective=loss
   else:loss,objective=worker.fit_epoch(m,train,plan)
   update=app.require_epoch_update(m,previous)
   drift=math.sqrt(sum(float(np.square(m.params[k]-parent.params[k]).sum()) for k in stability.CORE))
   trace.append(dict(epoch=epoch,source_loss=float(loss),source_objective=float(objective),learning_rate=rate,backbone_distance=drift,update=update))
  checkpoint=folder/'checkpoint.npz';m.save(checkpoint);loaded=app.backend(key).load(checkpoint);np.testing.assert_array_equal(m.predict(train['x'][:64]),loaded.predict(train['x'][:64]))
  result=dict(**job,checkpoint_sha256=sha(checkpoint),parent_sha256=sha(parent_path),seconds=time.monotonic()-start,source_rows=len(fit),steps_added=m.meta['steps']-parent.meta['steps'],optimizer_preserved=True,migration_delta=0.,trace=trace,development_validation_accessed=False,external_data_accessed=False)
  if held is not None:result.update(held_metrics=metrics(key,m,held),parent_held_metrics=metrics(key,parent,held))
  write(file,result);print(json.dumps({k:v for k,v in result.items() if k!='trace'}),flush=True)
def finalize():
 reg=read(OUT/'preregistration.json');files=[OUT/'jobs'/j['id']/'result.json' for j in reg['jobs']]
 assert all(f.exists() for f in files),'Complete all predeclared runs before development evaluation'
 report_path=OUT/'summary.json'
 if report_path.exists():raise FileExistsError('Development gate already evaluated; do not retune against it')
 roster={j['id']:dict(checkpoint_sha256=read(f)['checkpoint_sha256'],result_sha256=sha(f)) for j,f in zip(reg['jobs'],files)}
 frozen=OUT/'frozen-endpoints.json'
 if not frozen.exists():write(frozen,dict(preregistration_sha256=sha(OUT/'preregistration.json'),jobs=roster,frozen_at=datetime.now(timezone.utc).isoformat()))
 else:assert read(frozen)['jobs']==roster
 report={}
 for key in 'ABC':
  parent=app.backend(key).load(ROOT/PARENTS[key]);val=app.rows_data(rows(key,'validation'),parent)
  assert sha(ROOT/PACK[key]/'public/validation.jsonl')==reg['source_sha256'][key]['validation']
  parent_value=metrics(key,parent,val);arms={}
  for arm in ('matched','l2sp'):
   src=[read(f) for f in files if (d:=read(f))['task']==key and d['phase']=='source' and d['arm']==arm]
   means=lambda field:{k:float(np.mean([x[field][k] for x in src])) for k in src[0][field]}
   held=means('held_metrics');parent_held=means('parent_held_metrics');fold_wins=sum(app.improves(key,x['held_metrics'],x['parent_held_metrics']) for x in src)
   source_ok=app.improves(key,held,parent_held) and fold_wins>=2
   if key!='A':source_ok=source_ok and held['device_mean_rmse']<=parent_held['device_mean_rmse']
   full=[]
   for seed in (42,43,44):
    name=f'{key}-full-{arm}-seed{seed}';folder=OUT/'jobs'/name;m=app.backend(key).load(folder/'checkpoint.npz');assert sha(folder/'checkpoint.npz')==roster[name]['checkpoint_sha256']
    full.append(dict(seed=seed,metrics=metrics(key,m,val),checkpoint=str((folder/'checkpoint.npz').relative_to(ROOT)),sha256=roster[name]['checkpoint_sha256']))
   mean={f:float(np.mean([r['metrics'][f] for r in full])) for f in parent_value};std={f:float(np.std([r['metrics'][f] for r in full],ddof=1)) for f in parent_value};wins=sum(app.improves(key,r['metrics'],parent_value) for r in full)
   eligible=source_ok and wins>=2 and app.improves(key,mean,parent_value) and app.improves(key,full[0]['metrics'],parent_value)
   arms[arm]=dict(source_mean=held,source_parent_mean=parent_held,source_wins=fold_wins,source_eligible=bool(source_ok),full=full,development_mean=mean,development_std=std,development_wins=wins,eligible=bool(eligible))
  choices=[a for a in arms if arms[a]['eligible']];choices.sort(key=lambda a:-arms[a]['source_mean']['macro_f1'] if key=='A' else arms[a]['source_mean']['rmse'])
  chosen=choices[0] if choices else None;candidate=arms[chosen]['full'][0] if chosen else None
  report[key]=dict(parent_metrics=parent_value,arms=arms,selected_arm=chosen or 'retain_parent',selected_metrics=candidate['metrics'] if candidate else parent_value,selected_checkpoint=candidate['checkpoint'] if candidate else PARENTS[key],selected_sha256=candidate['sha256'] if candidate else sha(ROOT/PARENTS[key]))
 write(report_path,dict(preregistration_sha256=sha(OUT/'preregistration.json'),tasks=report,completed_jobs=len(files),epochs=sum(j['epochs'] for j in reg['jobs']),external_validation_scored=False,audit_scored=False,platform_submitted=False))
 print(json.dumps({k:dict(selected=v['selected_arm'],metrics=v['selected_metrics'],arms={a:dict(source_ok=b['source_eligible'],development=b['development_mean'],eligible=b['eligible']) for a,b in v['arms'].items()}) for k,v in report.items()}),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('command',choices=['freeze','source','full','finalize']);a=p.parse_args()
 if a.command in ('source','full'):run(a.command)
 else:globals()[a.command]()
