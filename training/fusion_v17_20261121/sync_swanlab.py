"""Upload all fixed-endpoint results, including failed arms, with epoch traces."""
import argparse,importlib.util,json,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'output/continuation_fusion_v17_20261121'
spec=importlib.util.spec_from_file_location('sync_base',ROOT/'output/continuation_abc_v13_20261120/sync_swanlab_stage1.py');helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
read=helper.read;save=helper.save
def payload(stage):
    task=stage[0];prefix='A-refinement' if stage=='A-long' else task
    protocol=read(OUT/('A-refinement-protocol.json' if stage=='A-long' else 'protocol.json'))
    evaluation=read(OUT/(prefix+'-evaluation.json'))
    lookup={e['checkpoint']['sha256']:e['metrics'] for arm in evaluation['arms'].values() for e in arm['entries']}
    catalog=[];points=[]
    for j in protocol['jobs']:
        if j['task']!=task:continue
        r=read(OUT/'jobs'/j['id']/'result.json');catalog.append({k:v for k,v in r.items() if k!='trace'})
        for row in r['trace']:
            values={'source/loss':row['source_loss'],'source/objective':row['source_objective'],'optimizer/learning_rate':row['learning_rate'],'optimizer/steps':row['update']['steps_after'],'continuation/backbone_distance':row['backbone_distance'],'trial/index':len(catalog),'trial/epoch':row['epoch'],'trial/seed':r['seed']}
            values.update({'source/'+k:v for k,v in row['components'].items()})
            if row['epoch']==r['epochs']:values.update({'development_endpoint/'+k:v for k,v in lookup[r['checkpoint']['sha256']].items()})
            points.append(dict(step=len(points)+1,values=values))
    return dict(experiments=[dict(name=stage+'-v17-fusion-continuation-20261121',description='A 优先、C 次要的真实父检查点续训。逐 epoch 记录，三种子固定终点，保留全部失败方案。原开发集已反复用于调参；新下载数据尚未接入；外部验证与 audit 本轮不读取。',config=dict(profile=task+'-Tuning',version='v17',candidate_catalog=catalog,evaluation=evaluation,protocol=protocol,paid_calls=0,platform_submitted=False,added_external_training_rows=0,external_validation_scored=False,audit_scored=False),points=points)])
def upload(value):
    import swanlab
    swanlab.login(save=False);folder=helper.OUT/'swanlab';receipts=read(folder/'receipts.json') if (folder/'receipts.json').exists() else {}
    for e in value['experiments']:
        name=e['name'];fingerprint=helper.digest(e)
        if name in receipts:assert receipts[name]['payload_sha256']==fingerprint;continue
        active=folder/(name+'.active.json')
        if active.exists():raise RuntimeError('Reconcile pending upload '+name)
        run=swanlab.init(workspace='ptr',project='industrial-cpu-continuation',experiment_name=name,mode='online',logdir=str(folder/'logs'),config=helper.canonical_config(e['config']),description=e['description'],tags=['v17','20261121','true-continuation','no-platform-submit'])
        receipt=dict(run_id=run.id,url=run.url,profile=e['config']['profile'],payload_sha256=fingerprint);save(active,receipt)
        for point in e['points']:swanlab.log(point['values'],step=point['step'])
        swanlab.finish();receipts[name]=receipt;save(folder/'receipts.json',receipts);print('UPLOADED',name,receipt['url'],flush=True)
def verify(value):
    import swanlab
    api=swanlab.Api();folder=helper.OUT/'swanlab';receipts=read(folder/'receipts.json');verified=[]
    for e in value['experiments']:
        receipt=receipts[e['name']];run=api.run('ptr/industrial-cpu-continuation/'+receipt['run_id'])
        assert run.name==e['name'] and run.state=='FINISHED'
        assert run.profile['config']['profile']['value']==e['config']['profile']
        expected={}
        for p in e['points']:
            for k,v in p['values'].items():expected.setdefault(k,[]).append((p['step'],v))
        # Default metrics sampling is capped at 1500 points. Full-resolution
        # retrieval is required for the 2304-epoch long A comparison.
        series=run.metrics(keys=list(expected),all=True)['list']
        assert {c['key'] for c in series}==set(expected)
        for c in series:
            actual=sorted([(p.get('index',p.get('step')),p.get('data',p.get('value'))) for p in c['metrics']])
            wanted=expected[c['key']]
            assert len(actual)==len(wanted),(c['key'],len(actual),len(wanted))
            assert all(i==j and math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-9) for (i,a),(j,b) in zip(actual,wanted)),c['key']
        record=dict(name=e['name'],profile=e['config']['profile'],url=receipt['url'],verified_series=len(series),verified_points=sum(map(len,expected.values())),full_resolution=True,passed=True)
        verified.append(record);print('VERIFIED',json.dumps(record),flush=True)
    save(folder/'verification.json',verified)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['A','C','A-long']);p.add_argument('command',choices=['prepare','upload','verify']);a=p.parse_args();helper.OUT=OUT/(a.stage+'-sync');value=payload(a.stage);file=helper.OUT/'swanlab/payload.json'
    if a.command=='prepare':
        if file.exists():assert read(file)==value
        else:save(file,value)
        print([(e['name'],len(e['points'])) for e in value['experiments']])
    else:
        assert read(file)==value
        (upload if a.command=='upload' else verify)(value)
