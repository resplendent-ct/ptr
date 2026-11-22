"""Publish all v19 diagnostics and true continuation traces, with development labels."""
import importlib.util,sys
from experiment import ROOT,OUT,read,save,sha
spec=importlib.util.spec_from_file_location('audit_sync',ROOT/'training/A_batch_audit_20261121/sync_swanlab.py');shared=importlib.util.module_from_spec(spec);spec.loader.exec_module(shared)

def build(kind):
    points=[];catalog=[]
    def diagnostic(name,metrics):
        catalog.append(name);points.append(dict(step=len(points)+1,values={f'{s}_development/{k}':metrics[s][k] for s in ['old','new'] for k in ['macro_f1','accuracy']}))
    if kind=='diagnostics':
        result=read(OUT/'diagnostic-results.json')
        for name,m in result['ablation'].items():diagnostic('ablation/'+name,m)
        for row in result['probes']:
            diagnostic(row['id']+'/standalone',row['standalone'])
            for w,m in row['blends'].items():diagnostic(row['id']+'/blend'+w,m)
        for filename in ['guard-probes.json','odds-probes.json','route-probes.json','route-refinement.json','consensus-probes.json','bounded-probes.json']:
            value=read(OUT/filename)
            rows=value['probes']
            for i,row in enumerate(rows):diagnostic(filename+'/'+str(row.get('id',i)),row['metrics'])
        description='A 漂移诊断全部方案；横轴是实验序号，不是训练 epoch。Batch2 与 Batch3–6 均为开发数据，不能当独立测试。包括未采用和退步方案。'
        config=dict(profile='A-Tuning',record_kind='generalization_diagnostic',catalog=catalog,source_only_fitting=True,development='Batch2 and Batch3-6 reused for selection',sealed_test_scored=False,platform_submitted=False)
    elif kind=='continuation':
        protocol=read(OUT/'training-protocol.json');evaluation=read(OUT/'evaluation.json');lookup={r['id']:r for r in evaluation['candidates']}
        for index,job in enumerate(protocol['jobs'],1):
            result=read(OUT/'jobs'/job['id']/'result.json')
            for row in result['trace']:
                values={'train/loss':row['loss'],'train/backbone_distance':row['backbone_distance'],'optimizer/steps':row['update']['steps_after'],'trial/index':index,'trial/epoch':row['epoch'],'trial/seed':job['seed'],'fusion/guard_strength':row['guard_strength']}
                values.update({'train/'+k:v for k,v in row['components'].items()})
                if row['epoch']==job['epochs']:
                    candidate=lookup[job['id']]
                    for s,m in candidate['metrics'].items():
                        values.update({f'{s}_development/{k}':m['pooled'][k] for k in ['macro_f1','accuracy']})
                        values[f'{s}_development/toluene_recall']=m['pooled']['recall'][5]
                        for b,v in m['by_batch'].items():
                            for k in ['macro_f1','accuracy']:values[f'batch_{b}/{k}']=v[k]
                    values.update({'selection/old_preserved':int(candidate['old_preserved']),'selection/new_passed':int(candidate['new_passed'])})
                points.append(dict(step=len(points)+1,values=values))
        description='v19 真实续训：三方案×三种子×16 epoch，仅 Batch1，继承参数与 Adam。旧指标不退步版与更强时间开发集版分开保留。Batch7–10 未读取；未提交平台；本轮无 Qwen 调用。'
        config=dict(profile='A-Tuning',record_kind='source_only_guarded_continuation',protocol=protocol,parent_metrics=evaluation['parent'],arm_summary=evaluation['arms'],selected_strict=evaluation['selected_strict'],selected_tradeoff=evaluation['selected_tradeoff'],point_semantics='144 actual epochs across nine fixed jobs; development metrics logged only at each fixed endpoint',sealed_test_scored=False,paid_calls=0,platform_submitted=False)
    else:raise ValueError(kind)
    return dict(name=f'A-{kind}-20261121-generalization-v19',description=description,config=shared.canonical_config(config),points=points)

def upload(payload,folder):
    import swanlab
    if (folder/'receipt.json').exists():
        assert read(folder/'receipt.json')['payload_sha256']==shared.digest(payload);return
    if (folder/'active.json').exists():raise RuntimeError('Reconcile existing run first')
    swanlab.login(save=False)
    run=swanlab.init(workspace='ptr',project='industrial-cpu-continuation',experiment_name=payload['name'],mode='online',logdir=str(folder/'logs'),config=payload['config'],description=payload['description'],tags=['20261121','A-generalization-v19','local-research','development-only','no-platform-submit'])
    receipt=dict(run_id=run.id,url=run.url,payload_sha256=shared.digest(payload));save(folder/'active.json',receipt)
    for row in payload['points']:swanlab.log(row['values'],step=row['step'])
    swanlab.finish();save(folder/'receipt.json',receipt);print('UPLOADED',receipt['url'],flush=True)

if __name__=='__main__':
    kind,command=sys.argv[1:];payload=build(kind);folder=OUT/'swanlab'/kind
    if command=='prepare':
        if (folder/'payload.json').exists():assert read(folder/'payload.json')==payload
        else:save(folder/'payload.json',payload)
        print('PREPARED',kind,len(payload['points']))
    else:
        assert read(folder/'payload.json')==payload
        (upload if command=='upload' else shared.verify)(payload,folder)
