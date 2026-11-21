"""Publish completed LoRA experiments with stable task profile groups."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swanlab_profiles import canonical_profile, canonical_config
import argparse
import hashlib
import json
import math
from pathlib import Path

OUT=Path(__file__).resolve().parent
WORKSPACE='ptr'
PROJECT='industrial-cpu-continuation'


def read(name):
    return json.loads((OUT/name).read_text())


def save(name,obj):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')


def build():
    complete=read('completion.json');accept=read('acceptance_result.json')
    assert complete['status']=='training_completed' and not accept['all_three_passed']
    events=[json.loads(x) for x in (OUT/'events.jsonl').read_text().splitlines()]
    original={x['update']:x for x in events if x['event']=='optimizer_update'}
    resumed={x['update']:x for x in events if x['event']=='resumed_optimizer_update'}
    lineage={n:(original[n] if n<=24 else resumed[n]) for n in range(1,37)}
    config=read('training_config.json')
    config.update(profile='Qwen-LoRA',dataset_version='20261118-v1',
                  recording='post_training_replay_of_real_logs',
                  effective_optimizer_updates=36,total_acknowledged_updates=46,
                  replayed_unsaved_updates=10,selected_epoch=3,
                  selected_sampler=complete['selected']['sampler']['path'],
                  complete_training_state=complete['selected']['state']['path'],
                  scope='Qwen LoRA training and held-out route test; not industrial acceptance',
                  parser_repair='Strip terminal tokenizer EOS only; raw text preserved',
                  industrial_20pct_target_passed=False)
    points=[]
    for n,e in lineage.items():
        v={'progress/epoch':e['epoch'],'progress/effective_optimizer_updates':n,
           'train/loss_per_answer_token':e['loss_per_answer_token'],
           'train/answer_tokens':e['answer_tokens']}
        v.update({'optimizer/'+k:val for k,val in e['optimizer_metrics'].items()})
        if n in original and n>24:
            v['recovery/discarded_attempt_loss']=original[n]['loss_per_answer_token']
        if n%12==0:
            epoch=n//12;dev=read(f'evaluations/epoch-{epoch}-dev.json')['summary']
            v.update({'dev/'+k:val for k,val in dev.items()})
            v['train/epoch_mean_loss']=sum(lineage[i]['loss_per_answer_token'] for i in range(n-11,n+1))/12
        points.append(dict(step=n,values=v))
    final={'result/selected_epoch':3,'result/effective_optimizer_updates':36,
           'result/total_acknowledged_updates':46,'result/replayed_unsaved_updates':10,
           'result/industrial_20pct_target_passed':0}
    for label in ['base_test','sft_test']:
        final.update({label+'/'+k:v for k,v in complete[label].items()})
    for task,row in complete['paired_planner_test'].items():
        final.update({f'paired_planner/{task}/{k}':int(v) if isinstance(v,bool) else v for k,v in row.items()})
    points.append(dict(step=37,values=final))
    experiments=[dict(name='Qwen-LoRA-v1-20261118',config=config,points=points,
         description='真实 PyTRIO Qwen3.8-27B LoRA 微调，3 epochs；中断后从第2轮完整状态恢复。主曲线是最终36次更新；10次未保存重做更新单独标注。dev选中第3轮；留出路线测试不替代工业模型目标。A/B/C 20%目标未达成。')]
    for task,result in accept['tasks'].items():
        root=OUT/'official_validation'/task
        profile=task+'-Qwen-LoRA';unit='' if task=='A' else ('_minutes' if task=='B' else '_cycles')
        cfg=dict(profile=profile,dataset=task,dataset_version='20261118-v1',
                 recording='post_training_real_cpu_epoch_records',
                 qwen_sampler=accept['model_path'],qwen_epoch=3,
                 validation_sha256=result['validation_sha256'],
                 final_checkpoint_sha256=result['selected_checkpoint_sha256'],
                 original_parent='official CPU checkpoint',
                 historical_best=result['baseline_best'],target_20pct=result['target'],
                 stop_reason=result['stop_reason'],target_passed=False,
                 scope=accept['evaluation_scope'],round_protocol=accept['protocol'])
        metric=lambda m:{'validation/'+k+unit:v for k,v in m.items()}
        pts=[dict(step=0,values=metric(result['initial']))];step=0
        for work in sorted(root.glob('round-*')):
            if not (work/'training.json').exists():continue
            train=json.loads((work/'training.json').read_text());rnd=int(work.name.split('-')[1])
            for row in train['trace']:
                step+=1;v=metric(row['metrics'])
                v.update({'train/loss':row['loss'],'progress/round':rnd,
                          'progress/round_epoch':row['epoch'],'progress/optimizer_steps':row['steps'],
                          'selection/new_best':int(row['epoch']==train['best_epoch'])})
                pts.append(dict(step=step,values=v))
        last={f'result/validation_{k}{unit}':v for k,v in result['final'].items()}
        last.update({'result/historical_best':result['baseline_best'],'result/target_20pct':result['target'],
                     'result/relative_error_reduction':result['relative_error_reduction'],
                     'result/target_passed':0,'result/independent_reload_matched':1,
                     'result/executed_cpu_epochs':step})
        pts.append(dict(step=step+1,values=last))
        experiments.append(dict(name=profile+'-v1-official-validation-20261118',config=cfg,points=pts,
             description='微调后Qwen选择有限CPU训练路线；从官方原始父模型开始，使用原官方公开验证集逐epoch实测。与历史最佳比较，20%误差降低目标未达成。此为本地公开验证，不是平台或隐藏测试成绩。'))
    return dict(workspace=WORKSPACE,project=PROJECT,experiments=experiments,
                contents='Aggregate training/evaluation metrics, configuration and hashes. No raw samples, per-sample predictions, credential values or local absolute paths.')


def digest(obj):
    return hashlib.sha256(json.dumps(obj,ensure_ascii=False,sort_keys=True).encode()).hexdigest()


def upload(payload):
    import swanlab
    swanlab.login(save=False)
    receipts=read('swanlab/receipts.json') if (OUT/'swanlab/receipts.json').exists() else {}
    for e in payload['experiments']:
        name=e['name'];entry_hash=digest(e)
        if name in receipts:
            assert receipts[name]['payload_sha256']==entry_hash
            continue
        active=OUT/'swanlab'/f'{name}.active.json'
        if active.exists():raise RuntimeError('Unfinished upload exists; reconcile before creating another run: '+name)
        run=swanlab.init(workspace=WORKSPACE,project=PROJECT,experiment_name=name,mode='online',
                         logdir=str(OUT/'swanlab/logs'),config=canonical_config(e['config']),description=e['description'],
                         tags=['Qwen-LoRA','20261118-v1','20pct-not-achieved'])
        receipt=dict(run_id=run.id,url=run.url,profile=canonical_profile(e['config']['profile']),payload_sha256=entry_hash)
        save(str(active.relative_to(OUT)),receipt)
        for p in e['points']:swanlab.log(p['values'],step=p['step'])
        swanlab.finish()
        receipts[name]=receipt;save('swanlab/receipts.json',receipts)
        print('UPLOADED',name,receipt['url'],flush=True)
    return receipts


def verify(payload):
    import swanlab
    api=swanlab.Api();receipts=read('swanlab/receipts.json');verified=[]
    for e in payload['experiments']:
        receipt=receipts[e['name']];run=api.run(WORKSPACE+'/'+PROJECT+'/'+receipt['run_id'])
        assert run.name==e['name'] and run.state=='FINISHED'
        assert run.profile['config']['profile']['value']==canonical_profile(e['config']['profile'])
        expected={}
        for pt in e['points']:
            for k,v in pt['values'].items():expected.setdefault(k,[]).append((pt['step'],v))
        series=[];keys=list(expected)
        for start in range(0,len(keys),24):series.extend(run.metrics(keys=keys[start:start+24],sample=1500)['list'])
        assert {x['key'] for x in series}==set(expected)
        for col in series:
            actual=sorted(col['metrics'],key=lambda p:p['index']);wanted=expected[col['key']]
            assert len(actual)==len(wanted),col['key']
            assert all(p['index']==n and math.isclose(p['data'],v,rel_tol=1e-12,abs_tol=1e-9) for p,(n,v) in zip(actual,wanted)),col['key']
        record=dict(name=e['name'],profile=canonical_profile(e['config']['profile']),url=receipt['url'],
                    verified_series=len(series),verified_points=sum(map(len,expected.values())),passed=True)
        verified.append(record);print('VERIFIED',json.dumps(record),flush=True)
    save('swanlab/verification.json',verified)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--upload',action='store_true');ap.add_argument('--verify',action='store_true');args=ap.parse_args()
    payload=build();path=OUT/'swanlab/payload.json'
    if not args.upload and not args.verify:
        save('swanlab/payload.json',payload)
        print(json.dumps([dict(name=e['name'],profile=canonical_profile(e['config']['profile']),points=len(e['points'])) for e in payload['experiments']]))
    else:
        assert read('swanlab/payload.json')==payload
        if args.upload:upload(payload)
        if args.verify:verify(payload)
