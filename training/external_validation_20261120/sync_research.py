"""Upload immutable candidate/endpoint diagnostics, including negative results."""
import argparse,importlib.util,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'output/continuation_abc_v13_20261120'
spec=importlib.util.spec_from_file_location('sync_helpers',OUT/'sync_swanlab_stage1.py');helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
helper.OUT=OUT/'research-sync'
read=helper.read;save=helper.save
def build():
 experiments=[];study=OUT/'paper-study';registration=read(study/'preregistration.json');summary=read(study/'summary.json')
 for key in 'ABC':
  points=[];catalog=[]
  for job in registration['jobs']:
   if job['task']!=key:continue
   file=study/key/(job['arm']+'-'+str(job['seed']))/'result.json';r=read(file)
   catalog.append({k:v for k,v in r.items() if k!='trace'})
   values={'development/'+k:v for k,v in r['metrics'].items()}
   values.update(seed=r['seed'],method={'erm':0,'sam':1,'equal_group':2,'group_dro':3}[r['arm']],train_epochs=r['epochs'],train_seconds=r['seconds'],source_loss_final=r['trace'][-1]['loss'],backbone_steps=r['trace'][-1]['update']['steps_after'],passes_parent_guard=int(r['improves_parent']))
   points.append(dict(step=len(points)+1,values=values))
  experiments.append(dict(name=key+'-paper-methods-fixed-endpoints-20261120',description='预注册 3 种子固定终点对照；每 step 是一个完整实验，不是 epoch。全部保留负结果。A: ERM/SAM；B/C: ERM/固定等设备权重/混合 Group DRO。未通过父模型双指标保留条件的方法未采纳。',config=dict(profile=key+'-Tuning',stage='paper-method-fixed-endpoints',preregistration_sha256=helper.sha(study/'preregistration.json'),papers=registration['papers'],candidate_catalog=catalog,summary=summary['tasks'][key],model_selection_uses_external=False,external_training=False,platform_submitted=False,paid_model_calls=0,point_semantics='one complete fixed-endpoint trial per step; method 0 ERM, 1 SAM, 2 equal-group, 3 GroupDRO'),points=points))
 ext=read(ROOT/'output/external_validation_20261120/model-evaluation/results.json')
 for key in 'BC':
  rows=[r for r in ext['results'] if r['task']==key]
  points=[dict(step=i+1,values={'external_validation/'+k:v for k,v in r['metrics'].items()}) for i,r in enumerate(rows)]
  experiments.append(dict(name=key+'-external-generalization-diagnostic-20261120',description='冻结模型后的单次外部验证诊断；每 step 对应配置内模型清单。FEMTO/PHM08 未参与训练、早停或模型选择，audit 尚未评分。跨工况/采样窗口差异必须与过拟合区分。',config=dict(profile=key+'-Tuning',stage='external-validation',catalog=rows,frozen_models_sha256=ext['frozen_models_sha256'],dataset_manifest=read(ROOT/'data/external-validation-20261120'/key/'manifest.json'),selection_allowed=False,training_allowed=False,audit_evaluated=False,platform_submitted=False,point_semantics='one frozen model checkpoint per step, see ordered catalog'),points=points))
 for key in 'BC':
  catalog=[];points=[]
  excluded={'paper-study','research-sync','swanlab','repo-payload','github-workspace','prediction-contract','parent-contract'}
  for f in sorted(OUT.rglob('training.json')):
   rel=f.relative_to(OUT)
   if any(p in excluded for p in rel.parts) or not rel.parts[0].startswith(key+'-'):continue
   # Stage 1 already has its immutable complete per-epoch uploads.
   if rel.parts[0] in ('B-mlp','C-mlp','B-capacity','C-start'):continue
   r=read(f)
   if not all(k in r for k in ('selected','parent','epochs','best_epoch')):continue
   catalog.append(dict(path=str(rel),parent=r['parent'],selected=r['selected'],epochs=r['epochs'],best_epoch=r['best_epoch'],sha256=helper.sha(f),note='Earlier development-set exploration, before paper-study preregistration; not independent validation'))
   points.append(dict(step=len(points)+1,values={'development/rmse':r['selected']['rmse'],'development/mae':r['selected']['mae'],'epochs':r['epochs'],'best_epoch':r['best_epoch']}))
  experiments.append(dict(name=key+'-source-continuation-stage2-catalog-20261120',description='前期源域续训实验目录，包括不改进的结果。每 step 为一个候选；这些实验使用过原开发验证集，不能解释为独立泛化证据。',config=dict(profile=key+'-Tuning',stage='earlier-source-development-exploration',candidate_catalog=catalog,not_final_generalization_claim=True,external_training=False,platform_submitted=False,point_semantics='one earlier source-development trial per step'),points=points))
 return dict(experiments=experiments)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','upload','verify']);a=p.parse_args();payload=build();f=helper.OUT/'swanlab/payload.json'
 if a.command=='prepare':
  if f.exists():assert read(f)==payload
  else:save(f,payload)
  print([(e['name'],len(e['points'])) for e in payload['experiments']])
 else:
  assert read(f)==payload
  getattr(helper,a.command)(payload)
