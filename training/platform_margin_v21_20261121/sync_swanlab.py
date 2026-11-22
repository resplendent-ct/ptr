"""Separate offline real-training replays from the one actual Qwen SDK round."""
from replay import *
import importlib.util
spec=importlib.util.spec_from_file_location('shared_sync',ROOT/'training/A_batch_audit_20261121/sync_swanlab.py');shared=importlib.util.module_from_spec(spec);spec.loader.exec_module(shared)
def build(kind):
 points=[]
 if kind.startswith('replay-'):
  reports={k:json.loads((OUT/f'replay-{k}.json').read_text()) for k in [kind[-1]]}
  for k,report in reports.items():
   for row in report['rounds']:
    values={f'{k}/public_development/{m}':v for m,v in row['metrics'].items()}
    tr=row['training'];values.update({f'{k}/round':row['round'],f'{k}/epochs':tr['epochs'] if tr else 0,f'{k}/simulated_model_calls':row['model_calls']})
    points.append(dict(step=len(points)+1,values=values))
  if 'A' in reports:points.append(dict(step=31,values={'A/temporal_development/'+k:v for k,v in reports['A']['local_temporal_development'].items()}))
  config=dict(profile=kind[-1]+'-Harness',record_kind='offline_real_SDK_training_simulated_host_and_model',reports=reports,paid_calls=0,official_platform_run=False)
  description='A/B/C 各10轮真实CPU续训重放；宿主与模型回执均模拟。A由官方父检查点取得Batch3-6合并准确率90.57%。B/C保留原路线，未宣称达到历史本地最佳。'
 else:
  report=json.loads((OUT/'live-qwen-round/result.json').read_text())
  for row in report['training']['trace']:
   values={'train/loss':row['loss'],'train/steps':row['steps'],'train/epoch':row['epoch']}
   values.update({'endpoint_development/'+k:v for k,v in row['metrics'].items()});points.append(dict(step=row['epoch'],values=values))
  points.append(dict(step=17,values={'selected_development/'+k:v for k,v in report['selected_metrics'].items()}))
  config=dict(profile='A-Reproduction',record_kind='one_real_Qwen_local_SDK_round',result=report,sampling_requests=1,official_platform_run=False,call_id_scope='local correlation to real PyTRIO response')
  description='一次真实Qwen由Harness调用，选择fusion_lr2e-06，完成16epoch真实续训；端点90.48%，保留门槛选择父模型90.57%。Batch3-6已用于开发选择；不是隐藏测试。'
 config.update(source_fitting='Batch1 only',development='Batch2 and Batch3-6 reused for model selection',sealed_test_scored=False)
 return dict(name=f'v21-{kind}-20261121',description=description,config=shared.canonical_config(config),points=points)
def upload(payload,folder):
 import swanlab
 if (folder/'receipt.json').exists():assert shared.read(folder/'receipt.json')['payload_sha256']==shared.digest(payload);return
 assert not (folder/'active.json').exists(),'Reconcile existing run first'
 swanlab.login(save=False)
 run=swanlab.init(workspace='ptr',project='industrial-cpu-continuation',experiment_name=payload['name'],mode='online',logdir=str(folder/'logs'),config=payload['config'],description=payload['description'],tags=['20261121','platform-margin-v21','development-only'])
 receipt=dict(run_id=run.id,url=run.url,payload_sha256=shared.digest(payload));shared.save(folder/'active.json',receipt)
 for row in payload['points']:swanlab.log(row['values'],step=row['step'])
 swanlab.finish();shared.save(folder/'receipt.json',receipt);print('UPLOADED',receipt['url'],flush=True)
if __name__=='__main__':
 kind,command=sys.argv[1:];payload=build(kind);folder=OUT/'swanlab'/kind
 if command=='prepare':shared.save(folder/'payload.json',payload);print('PREPARED',kind,len(payload['points']))
 else:
  assert shared.read(folder/'payload.json')==payload
  (upload if command=='upload' else shared.verify)(payload,folder)
