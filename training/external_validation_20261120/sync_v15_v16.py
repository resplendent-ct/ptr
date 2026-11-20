"""New immutable external follow-up; keep earlier source training logs intact."""
import argparse,importlib.util,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'output/external_validation_20261120/v15-v16-followup'
spec=importlib.util.spec_from_file_location('sync',ROOT/'training/averaging_v15_20261120/sync_swanlab.py');sync=importlib.util.module_from_spec(spec);spec.loader.exec_module(sync)
sync.helper.OUT=OUT;read=sync.read;save=sync.save
def payload():
    value=read(OUT/'results.json');reg=read(OUT/'frozen-models.json');experiments=[]
    for task in 'BC':
        rows=[r for r in value['results'] if r['task']==task]
        points=[]
        for i,r in enumerate(rows,1):
            values={'external_validation/'+k:v for k,v in r['metrics'].items()}
            for j,g in enumerate(r['groups'],1):
                values.update({'external_device_'+str(j)+'/'+k:g[k] for k in ('rmse','mae')})
            points.append(dict(step=i,values=values))
        experiments.append(dict(name=task+'-external-v15-v16-frozen-followup-20261120',description='用户询问新数据集成绩后，对已冻结候选做的外部诊断。每 step 为配置清单中的一个模型，不是训练 epoch。无训练、无校准、无按外部分数替换模型；audit 仍未评分。C 检查点未变，重复评估严格复现历史值。',config=dict(profile=task+'-Tuning',stage='external-followup-after-source-training',catalog=rows,roster_sha256=sync.helper.sha(OUT/'frozen-models.json'),validation=reg['validation_files'][task],source_commit=reg['source_commit'],training_performed=False,selection_performed=False,calibration_performed=False,audit_evaluated=False,platform_submitted=False,point_semantics='one frozen model per step, ordered catalog'),points=points))
    return dict(experiments=experiments)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','upload','verify']);a=p.parse_args();v=payload();path=OUT/'swanlab/payload.json'
    if a.command=='prepare':
        if path.exists():assert read(path)==v
        else:save(path,v)
        print([(e['name'],len(e['points'])) for e in v['experiments']])
    else:
        assert read(path)==v
        (sync.upload if a.command=='upload' else sync.helper.verify)(v)
