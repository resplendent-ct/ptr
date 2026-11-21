from common import *
import importlib.util
spec=importlib.util.spec_from_file_location('shared_sync',ROOT/'training/A_batch_audit_20261121/sync_swanlab.py')
shared=importlib.util.module_from_spec(spec);spec.loader.exec_module(shared)


def payload(key):
    data=read(OUT/'report-data.json');points=[]
    for e in [r for r in data['epochs'] if r['task']==key]:
        values={'train/epoch':e['epoch'],'train/loss':e['loss'],'train/seed':e['seed']}
        if e.get('update'):values['train/steps']=e['update']['steps_after']
        values.update({'development/'+k:v for k,v in e.get('metrics',{}).items()})
        points.append(dict(step=len(points)+1,values=values))
    names=['B'] if key=='B' else ['A','A-structural','A-damped'] if key=='A' else ['C','C-small-step']
    config=shared.canonical_config(dict(profile=key+'-Tuning',record_kind='source_only_controlled_experiments',
        jobs=[j for j in data['jobs'] if j['task']==key],protocols={n:read(OUT/n/'protocol.json') for n in names},
        training_epochs=data['training_epoch_counts'][key],platform_submitted=False,paid_calls=0,hidden_scores_available=False,sealed_test_scored=False,
        outcomes={n:{k:v for k,v in data['comparisons'][n].items() if k in ('selected_arm','selected_checkpoint','aggregate','hidden_target_verified')} for n in names}))
    return dict(name=f'v22-{key}-recovery-20261122',description='真实源数据训练；全部通过及未通过实验均保留。A时间批次为反复使用的开发集。无新增隐藏评测或Qwen付费调用。',config=config,points=points)


def upload(p,folder):
    import swanlab
    if (folder/'receipt.json').exists():assert shared.read(folder/'receipt.json')['payload_sha256']==shared.digest(p);return
    if (folder/'active.json').exists():raise RuntimeError('Reconcile active upload before retry')
    swanlab.login(save=False)
    run=swanlab.init(workspace='ptr',project='industrial-cpu-continuation',experiment_name=p['name'],mode='online',logdir=str(folder/'logs'),config=p['config'],description=p['description'],tags=['20261122','v22','development-only'])
    receipt=dict(run_id=run.id,url=run.url,payload_sha256=shared.digest(p));shared.save(folder/'active.json',receipt)
    for row in p['points']:swanlab.log(row['values'],step=row['step'])
    swanlab.finish();shared.save(folder/'receipt.json',receipt);print('UPLOADED',receipt['url'],flush=True)

if __name__=='__main__':
    key,command=sys.argv[1:];p=payload(key);folder=OUT/'swanlab'/key
    if command=='prepare':shared.save(folder/'payload.json',p)
    else:
        assert shared.read(folder/'payload.json')==p
        (upload if command=='upload' else shared.verify)(p,folder)
