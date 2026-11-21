"""Immutable phase uploads; all real epochs and failed endpoints retained."""
import argparse,importlib.util,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'output/continuation_stability_v14_20261120'
spec=importlib.util.spec_from_file_location('verified_sync',ROOT/'output/continuation_abc_v13_20261120/sync_swanlab_stage1.py');helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
read=helper.read;save=helper.save
def upload(value):
 import swanlab
 swanlab.login(save=False);folder=helper.OUT/'swanlab';receipts=read(folder/'receipts.json') if (folder/'receipts.json').exists() else {}
 for e in value['experiments']:
  name=e['name'];fingerprint=helper.digest(e)
  if name in receipts:assert receipts[name]['payload_sha256']==fingerprint;continue
  active=folder/(name+'.active.json')
  if active.exists():raise RuntimeError('Reconcile pending upload: '+name)
  run=swanlab.init(workspace='ptr',project='industrial-cpu-continuation',experiment_name=name,mode='online',logdir=str(folder/'logs'),config=helper.canonical_config(e['config']),description=e['description'],tags=['v14','20261120','source-stability','no-platform-submit'])
  receipt=dict(run_id=run.id,url=run.url,profile=e['config']['profile'],payload_sha256=fingerprint);save(active,receipt)
  for point in e['points']:swanlab.log(point['values'],step=point['step'])
  swanlab.finish();receipts[name]=receipt;save(folder/'receipts.json',receipts);print('UPLOADED',name,receipt['url'],flush=True)
def payload(phase):
 reg=read(OUT/'preregistration.json');summary=read(OUT/'summary.json') if phase=='full' else None;experiments=[]
 for key in 'ABC':
  jobs=[j for j in reg['jobs'] if j['task']==key and j['phase']==phase];catalog=[];points=[]
  for index,job in enumerate(jobs,1):
   r=read(OUT/'jobs'/job['id']/'result.json');catalog.append({k:v for k,v in r.items() if k!='trace'})
   for e in r['trace']:
    values={'source/loss':e['source_loss'],'source/objective':e['source_objective'],'optimizer/learning_rate':e['learning_rate'],'optimizer/steps':e['update']['steps_after'],'continuation/backbone_distance':e['backbone_distance'],'trial/index':index,'trial/epoch':e['epoch'],'trial/arm_l2sp':int(job['arm']=='l2sp'),'trial/seed':job['seed']}
    if e['epoch']==job['epochs']:
     if phase=='source':values.update({'source_held/'+k:v for k,v in r['held_metrics'].items()})
     else:
      endpoint=next(x for x in summary['tasks'][key]['arms'][job['arm']]['full'] if x['seed']==job['seed'])
      values.update({'development_endpoint/'+k:v for k,v in endpoint['metrics'].items()})
    points.append(dict(step=len(points)+1,values=values))
  config=dict(profile=key+'-Tuning',version='v14',phase=phase,preregistration_sha256=helper.sha(OUT/'preregistration.json'),parent=reg['parents'][key],plan=reg['plans'][key],paper=reg['paper'],l2sp_strength=reg['l2sp_strength'],candidate_catalog=catalog,partition_limit=reg['partition_limit'],validation_each_epoch=False,external_validation_scored=False,audit_scored=False,point_semantics='one actual source training epoch per step; trial index separates independently restarted parent continuations',paid_calls=0,platform_submitted=False)
  if summary:config['decision']=summary['tasks'][key]
  experiments.append(dict(name=f'{key}-v14-matched-L2SP-{phase}-20261120',description='真实续训：保留原配对/辅助任务训练目标，对照额外 L2-SP 固定父参数惩罚。每 step 为一个真实 epoch；终点才评分，负结果完整保留。训练集内分组已被继承父模型见过，只检验增量稳定性，不宣称独立泛化。外部和 audit 本轮均未评分。',config=config,points=points))
 return dict(experiments=experiments)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('phase',choices=['source','full']);p.add_argument('command',choices=['prepare','upload','verify']);a=p.parse_args();helper.OUT=OUT/(a.phase+'-sync');value=payload(a.phase);path=helper.OUT/'swanlab/payload.json'
 if a.command=='prepare':
  if path.exists():assert read(path)==value
  else:save(path,value)
  print([(e['name'],len(e['points'])) for e in value['experiments']])
 else:
  assert read(path)==value
  (upload if a.command=='upload' else helper.verify)(value)
