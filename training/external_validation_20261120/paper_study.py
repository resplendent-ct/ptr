"""Preregistered, fixed-endpoint source-only continuation ablations.

Run `freeze` BEFORE `run`. No external dataset is read by this trainer.
The development validation is read only after all epochs of each arm finish.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import argparse,copy,hashlib,importlib,json,sys,time
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
PKG=ROOT/'artifacts/contest-abc-historical-v13'
OUT=ROOT/'output/continuation_abc_v13_20261120/paper-study'
sys.path[:0]=[str(PKG),str(PKG/'official-sdk')]
import numpy as np
import contest_submission as app
PACK={'A':'cpu-a-guide-20261110-v1','B':'cpu-b-rul-20261110-v1','C':'cpu-c-guide-20261110-v1'}
PARENTS={
 'A':'output/continuation_a_v12_20261120/final-rounds/A/round-8/candidate/checkpoint.npz',
 'B':'output/continuation_abc_v13_20261120/B-historical-training/wide_grouped/checkpoint.npz',
 'C':'output/continuation_abc_v13_20261120/C-source-replay/checkpoint.npz'}
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):p.parent.mkdir(parents=True,exist_ok=True);app.write_json(p,v)
def runtime():
 return {str(p.relative_to(PKG)):digest(p) for p in sorted(PKG.rglob('*.py')) if not p.name.startswith('test_') and '__pycache__' not in str(p)}
def data(key,model,split):return app.rows_data([json.loads(l) for l in (ROOT/PACK[key]/'public'/(split+'.jsonl')).read_text().splitlines()],model)
def freeze():
 path=OUT/'preregistration.json'
 if path.exists():raise FileExistsError('Preregistration already frozen; never overwrite after results')
 jobs=[]
 for key in 'ABC':
  m=app.backend(key).load(ROOT/PARENTS[key]);d=data(key,m,'train');base=app.plans_for(key,m,d)['clean_polish']
  arms={'erm':{}}
  if key=='A':arms['sam']={'sam_rho':.05}
  else:arms.update(equal_group={'group_dro':dict(mixture=.25,eta=0.)},group_dro={'group_dro':dict(mixture=.25,eta=.01)})
  for name,changes in arms.items():
   for seed in (42,43,44):jobs.append(dict(task=key,arm=name,seed=seed,epochs=16 if key=='C' else 32,plan=dict(base,**changes)))
 spec=dict(version=1,frozen_at=datetime.now(timezone.utc).isoformat(),parents={k:dict(path=p,sha256=digest(ROOT/p)) for k,p in PARENTS.items()},
  source={k:{s:digest(ROOT/PACK[k]/'public'/(s+'.jsonl')) for s in ('train','validation')} for k in 'ABC'},
  runtime=runtime(),driver_sha256=digest(Path(__file__)),jobs=jobs,
  hypotheses={'A':'SAM may improve robustness of the inherited classifier backbone; experts train identically in both arms.',
              'BC':'Mixed Group DRO may reduce across-device risk; fixed equal-group weights isolate reweighting from adaptive hard-group emphasis.'},
  papers=['https://arxiv.org/abs/2010.01412','https://arxiv.org/abs/1911.08731','https://arxiv.org/abs/2007.01434'],
  budget='Equal epochs and optimizer updates within task; SAM has two gradient evaluations per batch, so not equal FLOPs. Report time separately.',
  selection='No per-epoch validation or early stopping. Compare all fixed endpoints. Consider a non-ERM arm only when its mean improves both metrics over ERM, at least two seeds improve the parent under the secondary guard, and fixed seed 42 improves the parent. Otherwise retain parent. No external-score selection.',
  external='One preregistered validation pass on B/C: official baseline, v12, source parent, every fixed method arm/seed. Audit reserved for one pass on frozen final candidates. Never train or select using these external scores.',
  limitations=['Small 3-seed pilot, not a significance claim','Group DRO is an epoch-level 25% mixed-risk adaptation, not an exact replication','A has no compatible independent external dataset','Old validation has been reused extensively; development results alone are not generalization evidence'])
 write(path,spec)
 protocol_path=ROOT/'data/external-validation-20261120/protocol.json'
 previous=json.loads(protocol_path.read_text());write(OUT/'external-protocol-before-study.json',previous)
 amended=dict(previous,version=2,amended_before_first_model_scoring=True,paper_study_preregistration_sha256=digest(path),evaluation_plan=spec['external'])
 write(protocol_path,amended)
 print(json.dumps(dict(preregistration=str(path),sha256=digest(path),jobs=len(jobs))),flush=True)
def run(only=None):
 spec=json.loads((OUT/'preregistration.json').read_text())
 assert runtime()==spec['runtime'],'Frozen runtime changed'
 assert digest(Path(__file__))==spec['driver_sha256'],'Frozen driver changed'
 for job in spec['jobs']:
  key=job['task']
  if only and key!=only:continue
  folder=OUT/key/(job['arm']+'-'+str(job['seed']));result_path=folder/'result.json'
  if result_path.exists():continue
  folder.mkdir(parents=True,exist_ok=True)
  p=ROOT/spec['parents'][key]['path'];assert digest(p)==spec['parents'][key]['sha256']
  m=app.backend(key).load(p);parent=copy.deepcopy(m);train=data(key,m,'train');plan=copy.deepcopy(job['plan']);plan['training_seed']=job['seed']
  assert digest(ROOT/PACK[key]/'public/train.jsonl')==spec['source'][key]['train']
  old=m.predict(train['x']);start=time.monotonic()
  if key=='A':
   app.expand_a(m,plan['hidden']);m.meta['learning_rate']=plan['learning_rate']
   if m.meta.get('gas_pair'):m.meta['gas_pair']['preserve_strength']=True
   for expert in m.meta.get('gas_experts',{}).values():expert['preserve_strength']=True
  else:
   worker=importlib.import_module(app.PACKAGES[key]+'.worker');worker.migrate(m,train['x'],plan)
  delta=float(np.max(abs(old-m.predict(train['x']))));assert delta<1e-8
  for g in ('params','first','second'):
   for name,v in getattr(parent,g).items():np.testing.assert_array_equal(getattr(m,g)[name][tuple(slice(0,n) for n in v.shape)],v)
  trace=[]
  for epoch in range(1,job['epochs']+1):
   previous=app.epoch_snapshot(m,parent)
   if key=='A':loss=m.fit(train['x'],train['y'],1,class_weights=plan['class_weights'],input_dropout=plan['input_dropout'],amplitude_jitter=plan.get('amplitude_jitter',0.),sam_rho=plan.get('sam_rho',0.),training_seed=job['seed'])[0]
   else:loss,_=worker.fit_epoch(m,train,plan)
   update=app.require_epoch_update(m,previous)
   trace.append(dict(epoch=epoch,loss=float(loss),update=update,group_dro=copy.deepcopy(m.meta.get('group_dro',{}))))
  elapsed=time.monotonic()-start;checkpoint=folder/'checkpoint.npz';m.save(checkpoint)
  # First development-validation access for this arm, after its endpoint is frozen.
  val=data(key,m,'validation');assert digest(ROOT/PACK[key]/'public/validation.jsonl')==spec['source'][key]['validation']
  metrics=app.measure(key,m,val);reloaded=app.backend(key).load(checkpoint)
  assert metrics==app.measure(key,reloaded,val)
  parent_metrics=app.measure(key,parent,val)
  result=dict(**job,metrics=metrics,parent_metrics=parent_metrics,parent_sha256=digest(p),checkpoint_sha256=digest(checkpoint),seconds=elapsed,
   migration_delta=delta,optimizer_preserved=True,validation_used_during_training=False,external_data_accessed=False,
   improves_parent=app.improves(key,metrics,parent_metrics),trace=trace)
  write(result_path,result);print(json.dumps({k:v for k,v in result.items() if k not in ('trace','plan')}),flush=True)
def summarize():
 spec=json.loads((OUT/'preregistration.json').read_text());report={}
 for key in 'ABC':
  arms={};rows=[json.loads((OUT/key/(j['arm']+'-'+str(j['seed']))/'result.json').read_text()) for j in spec['jobs'] if j['task']==key]
  for arm in sorted({r['arm'] for r in rows}):
   members=[r for r in rows if r['arm']==arm];fields=members[0]['metrics']
   arms[arm]=dict(metrics={f:dict(mean=float(np.mean([r['metrics'][f] for r in members])),std=float(np.std([r['metrics'][f] for r in members],ddof=1))) for f in fields},
    improves_parent=sum(r['improves_parent'] for r in members),mean_seconds=float(np.mean([r['seconds'] for r in members])))
  candidates=[]
  for arm in arms:
   if arm=='erm':continue
   candidate=next(r for r in rows if r['arm']==arm and r['seed']==42)
   if app.improves(key,{f:v['mean'] for f,v in arms[arm]['metrics'].items()},{f:v['mean'] for f,v in arms['erm']['metrics'].items()}) and arms[arm]['improves_parent']>=2 and candidate['improves_parent']:candidates.append(candidate)
  candidates.sort(key=lambda r:-r['metrics']['macro_f1'] if key=='A' else r['metrics']['rmse'])
  chosen=candidates[0] if candidates else None
  final=str((OUT/key/(chosen['arm']+'-42')/'checkpoint.npz').relative_to(ROOT)) if chosen else spec['parents'][key]['path']
  report[key]=dict(arms=arms,selected_method=chosen['arm'] if chosen else 'retain_source_parent',final_checkpoint=final,sha256=digest(ROOT/final),parent_metrics=rows[0]['parent_metrics'])
 write(OUT/'summary.json',dict(preregistration_sha256=digest(OUT/'preregistration.json'),tasks=report));print(json.dumps(report),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('command',choices=['freeze','run','summarize']);p.add_argument('--task',choices=list('ABC'));a=p.parse_args()
 if a.command=='run':run(a.task)
 else:globals()[a.command]()
