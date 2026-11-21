"""Sync actual audit, one-shot local validation, and all drift trial outcomes."""
import argparse,hashlib,json,math,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
AUDIT=ROOT/'output/A_batch_audit_20261121'
DRIFT=ROOT/'output/A_drift_v18_20261121'
sys.path.insert(0,str(ROOT/'training'))
from swanlab_profiles import canonical_config

def read(p):return json.loads(p.read_text())
def save(p,v):
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def digest(v):return hashlib.sha256(json.dumps(v,ensure_ascii=False,sort_keys=True).encode()).hexdigest()


def build(kind):
    if kind=='audit':
        result=read(AUDIT/'audit.json');source=read(AUDIT/'current-model-provenance.json')
        config=dict(profile='A-Audit',record_kind='data_provenance_audit',audit=result,current_model_provenance=source,
            later_user_authorized_local_research=True,platform_permission_confirmed=False,
            conclusion='No positive evidence of Batch 3-10 training/tuning in accessible records; historical label preparation occurred; absence of unrecorded use cannot be certified.',
            report='output/A_batch_audit_20261121/REPORT.md')
        points=[dict(step=1,values={'audit/files_scanned':result['scan']['files_scanned'],'audit/current_model_checks_passed':sum(source['checks'].values()),'audit/early_rounds_matching':result['early_rounds_matching'],'audit/platform_permission_confirmed':0})]
        description='数据来源审计记录。数值为审计计数，不是模型成绩；用户随后授权仅作本地研究评测，赛事许可仍未确认。'
    elif kind=='validation':
        report=read(AUDIT/'local-validation/evaluation.json');protocol=read(AUDIT/'local-validation/protocol.json')
        config=dict(profile='A-Validation',record_kind='local_temporal_validation',protocol=protocol,results=report,
            point_semantics='step1 official baseline; step2 frozen current v17; not training epochs',
            local_only=True,platform_permission_confirmed=False,sealed_test_scored=False,gradient_updates=0)
        points=[]
        for name in ('official_baseline','current_v17'):
            row=report['results'][name];m=row['pooled'];values={'validation/macro_f1':m['macro_f1'],'validation/accuracy':m['accuracy'],'validation/rows':m['rows']}
            for batch,metrics in row['by_batch'].items():
                for k in ('macro_f1','macro_f1_present_labels','accuracy'):
                    values[f'batch_{batch}/{k}']=metrics[k]
            for label,metrics in m['per_class'].items():
                for k in ('recall','f1','support'):values[f'class_{label}/{k}']=metrics[k]
            points.append(dict(step=len(points)+1,values=values))
        description='用户授权的同源时间外验证：Batch 3–6，共 4244 行，官方基线与固定 v17 各一次。Batch 7–10 未读取评测。不是官方隐藏成绩；不用于梯度或统计量拟合。'
    elif kind=='drift':
        report=read(DRIFT/'evaluation.json');protocol=read(DRIFT/'protocol.json')
        config=dict(profile='A-Tuning',record_kind='source_only_drift_continuation',protocol=protocol,evaluation=report,
            point_semantics='one actual epoch per step across nine catalogued runs',source='official Batch1 only',
            development='reused Batch2 clean and synthetic sensitivity variants',new_validation_used_for_selection=False)
        points=[];lookup={r['id']:r for r in report['candidates']}
        for index,job in enumerate(protocol['jobs'],1):
            result=read(DRIFT/'jobs'/job['id']/'result.json')
            for row in result['trace']:
                values={'train/loss':row['loss'],'optimizer/steps':row['steps'],'trial/index':index,'trial/epoch':row['epoch'],'trial/seed':job['seed']}
                values.update({'train/'+k:v for k,v in row['components'].items()})
                if row['epoch']==job['epochs']:
                    m=lookup[job['id']]['metrics']
                    values.update({'development/'+k:v for k,v in m['clean'].items()})
                    values.update({'synthetic_mean/'+k:v for k,v in m['synthetic_mean'].items()})
                    values['selection/passed']=int(lookup[job['id']]['passes'])
                points.append(dict(step=len(points)+1,values=values))
        description='三方案、三个固定种子、576 个真实续训 epoch。全部未通过预先确定的保留门槛，保留 v17。合成漂移指标不是独立验证；全部失败方案照实上传。'
    elif kind=='reproduction':
        result=read(AUDIT/'qwen-reproduction/reproduction.json');request=read(AUDIT/'qwen-reproduction/request.json')
        config=dict(profile='A-Reproduction',record_kind='one_real_qwen_directed_reproduction',recipe=request['recipe'],model=request['model'],sampler=request['sampler'],
            decision=read(AUDIT/'qwen-reproduction/decision.json'),checks=result['checks'],sampling_requests=1,
            maximum_reserved_cny=request['maximum_reserved_cny'],not_an_actual_invoice=True,new_validation_rescored=False,sealed_test_scored=False)
        points=[dict(step=r['epoch'],values=dict({'train/loss':r['loss']},**{'train/'+k:v for k,v in r['components'].items()})) for r in result['trace']]
        description='一次真实 Qwen Sampler 请求指导复现固定 v17：仅 Batch1 续训，核对参数、Adam、元数据与检查点摘要。未再评新验证集，未打开封存测试。'
    else:raise ValueError(kind)
    return dict(name=f'A-{kind}-20261121-batch-audit-v18',description=description,config=canonical_config(config),points=points)


def upload(payload,folder):
    import swanlab
    receipt=folder/'receipt.json'
    if receipt.exists():
        assert read(receipt)['payload_sha256']==digest(payload);return
    if (folder/'active.json').exists():raise RuntimeError('Reconcile active SwanLab upload before retry')
    swanlab.login(save=False)
    run=swanlab.init(workspace='ptr',project='industrial-cpu-continuation',experiment_name=payload['name'],mode='online',logdir=str(folder/'logs'),
        config=payload['config'],description=payload['description'],tags=['20261121','A-audit-v18','local-research','no-platform-submit'])
    value=dict(run_id=run.id,url=run.url,payload_sha256=digest(payload));save(folder/'active.json',value)
    for point in payload['points']:swanlab.log(point['values'],step=point['step'])
    swanlab.finish();save(receipt,value);print('UPLOADED',value['url'],flush=True)


def verify(payload,folder):
    import swanlab
    receipt=read(folder/'receipt.json');run=swanlab.Api().run('ptr/industrial-cpu-continuation/'+receipt['run_id'])
    assert run.name==payload['name'] and run.state=='FINISHED'
    assert run.profile['config']['profile']['value']==payload['config']['profile']
    expected={}
    for point in payload['points']:
        for k,v in point['values'].items():expected.setdefault(k,[]).append((point['step'],v))
    series=run.metrics(keys=list(expected),all=True)['list'];assert {s['key'] for s in series}==set(expected)
    for s in series:
        values=sorted((p.get('index',p.get('step')),p.get('data',p.get('value'))) for p in s['metrics'])
        assert len(values)==len(expected[s['key']])
        assert all(a==b and math.isclose(v,w,rel_tol=1e-12,abs_tol=1e-9) for (a,v),(b,w) in zip(values,expected[s['key']]))
    save(folder/'verification.json',dict(url=receipt['url'],passed=True,series=len(series),points=sum(map(len,expected.values()))))
    print('VERIFIED',receipt['url'],sum(map(len,expected.values())),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('kind',choices=['audit','validation','drift','reproduction']);p.add_argument('command',choices=['prepare','upload','verify']);a=p.parse_args()
    payload=build(a.kind);folder=AUDIT/'swanlab'/a.kind
    if a.command=='prepare':
        if (folder/'payload.json').exists():assert read(folder/'payload.json')==payload
        else:save(folder/'payload.json',payload)
        print('PREPARED',a.kind,len(payload['points']))
    else:
        assert read(folder/'payload.json')==payload
        (upload if a.command=='upload' else verify)(payload,folder)
