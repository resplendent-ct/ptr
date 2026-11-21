"""Immutable aggregate/epoch uploads; never uploads raw rows or secrets."""
import argparse,importlib.util,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'output/continuation_averaging_v15_20261120'
spec=importlib.util.spec_from_file_location('sync_base',ROOT/'output/continuation_abc_v13_20261120/sync_swanlab_stage1.py');helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
read=helper.read;save=helper.save
def payload(key):
    files=sorted((OUT/'jobs').glob(key+'-*/result.json'));catalog=[];points=[]
    evaluations=[read(OUT/(key+'-evaluation.json'))]
    if key=='B':evaluations.append(read(OUT/'B-refinement-evaluation.json'))
    lookup={e['checkpoint']['sha256']:e['metrics'] for ev in evaluations for arm in ev['arms'].values() for e in arm['entries']}
    for index,f in enumerate(files,1):
        r=read(f);catalog.append({k:v for k,v in r.items() if k!='trace'})
        for row in r['trace']:
            values={'source/loss':row['source_loss'],'source/objective':row['source_objective'],'optimizer/learning_rate':row['learning_rate'],'optimizer/steps':row['update']['steps_after'],'continuation/backbone_distance':row['backbone_distance'],'trial/index':index,'trial/epoch':row['epoch'],'trial/seed':r['seed']}
            if row.get('polynomial_loss') is not None:values['source/polynomial_loss']=row['polynomial_loss']
            if key=='C':values['averaging/count']=row['average_count']
            if row['epoch']==r['epochs']:
                for kind,cp in r['checkpoints'].items():values.update({'development_endpoint/'+kind+'/'+k:v for k,v in lookup[cp['sha256']].items()})
            points.append(dict(step=len(points)+1,values=values))
    experiments=[dict(name=key+'-v15-source-polynomial-SWA-20261120',description='真实续训研究；每 step 是真实 epoch，所有失败方案保留，三种子固定终点评估。原开发集已经反复用于调参；本轮没有访问外部验证或 audit，不宣称独立泛化提升。',config=dict(profile=key+'-Tuning',version='v15',candidate_catalog=catalog,evaluations=evaluations,protocol=read(OUT/'protocol.json'),refinement_protocol=read(OUT/'B-refinement-protocol.json') if key=='B' else None,paid_calls=0,platform_submitted=False,external_validation_scored=False,audit_scored=False),points=points)]
    if key=='B':
        report=read(OUT/'B-source-diagnostics.json');points=[]
        for r in report['folds']:
            for row in r['trace']:
                values={'source/loss':row['source_loss'],'source/objective':row['source_objective'],'optimizer/steps':row['update']['steps_after'],'trial/fold':r['fold'],'trial/epoch':row['epoch']}
                if row['epoch']==32:
                    for kind in ('parent','backbone_only','with_source_polynomial'):values.update({'held_source/'+kind+'/'+k:v for k,v in r[kind].items()})
                points.append(dict(step=len(points)+1,values=values))
        experiments.append(dict(name='B-v15-source-device-diagnostic-20261120',description='事后训练集内设备分组诊断。父模型见过这些标签，因此不是新设备独立验证；完整报告失败/退步，不据此挑选最优种子。',config=dict(profile='B-Tuning',diagnostic={k:v for k,v in report.items() if k!='folds'},source_seen_by_parent=True,post_selection=True,external_validation_scored=False,audit_scored=False,platform_submitted=False),points=points))
    return dict(experiments=experiments)
def upload(value):
    import swanlab
    swanlab.login(save=False);folder=helper.OUT/'swanlab';receipts=read(folder/'receipts.json') if (folder/'receipts.json').exists() else {}
    for e in value['experiments']:
        name=e['name'];fingerprint=helper.digest(e)
        if name in receipts:assert receipts[name]['payload_sha256']==fingerprint;continue
        active=folder/(name+'.active.json')
        if active.exists():raise RuntimeError('Reconcile pending upload: '+name)
        run=swanlab.init(workspace='ptr',project='industrial-cpu-continuation',experiment_name=name,mode='online',logdir=str(folder/'logs'),config=helper.canonical_config(e['config']),description=e['description'],tags=['v15','20261120','true-continuation','no-platform-submit'])
        receipt=dict(run_id=run.id,url=run.url,profile=e['config']['profile'],payload_sha256=fingerprint);save(active,receipt)
        for point in e['points']:swanlab.log(point['values'],step=point['step'])
        swanlab.finish();receipts[name]=receipt;save(folder/'receipts.json',receipts);print('UPLOADED',name,receipt['url'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('task',choices=['B','C']);p.add_argument('command',choices=['prepare','upload','verify']);a=p.parse_args();helper.OUT=OUT/(a.task+'-sync');value=payload(a.task);file=helper.OUT/'swanlab/payload.json'
    if a.command=='prepare':
        if file.exists():assert read(file)==value
        else:save(file,value)
        print([(e['name'],len(e['points'])) for e in value['experiments']])
    else:
        assert read(file)==value
        (upload if a.command=='upload' else helper.verify)(value)
