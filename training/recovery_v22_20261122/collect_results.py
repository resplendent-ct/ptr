"""Build a deduplicated evidence index for the reports and tracking upload."""
from common import *


def collect():
    comparisons={name:read(OUT/name/'comparison.json') for name in ['B','A','A-structural','A-damped','C','C-small-step']}
    jobs=[];epochs=[]
    for path in sorted((OUT/'B').glob('seed*/*/round*/result.json')):
        r=read(path);seed=int(path.parts[-4][4:]);arm=path.parts[-3];job_id=f'B/{seed}/{arm}/{path.parent.name}'
        jobs.append(dict(task='B',id=job_id,seed=seed,arm=arm,epoch_count=r['epochs'],best_epoch=r['best_epoch'],record=str(path.relative_to(ROOT))))
        for e in r['trace']:epochs.append(dict(task='B',job=job_id,seed=seed,range_guard_applied='short_life_tolerance' in r['plan'],**e))
    a_results=[];c_results=[]
    for group in ['A','A-structural','A-damped','C','C-small-step']:
        for path in sorted((OUT/group).glob('*/summary.json')):
            r=read(path);trace=r.get('trace',r.get('training',{}).get('trace',[]));job_id=group+'/'+path.parent.name
            jobs.append(dict(task=group[0],id=job_id,seed=r['seed'],arm=r['id'],epoch_count=len(trace),best_epoch=r.get('training',{}).get('best_epoch'),record=str(path.relative_to(ROOT))))
            for e in trace:epochs.append(dict(task=group[0],job=job_id,seed=r['seed'],**e))
            item=dict(group=group,**{k:v for k,v in r.items() if k not in ('trace','training')})
            if group[0]=='A':a_results.append(item)
            else:
                best=min(trace,key=lambda t:t['metrics']['rmse'])
                item['best_attempt']=best;item['last_attempt']=trace[-1];c_results.append(item)
    result=dict(date='2026-11-22',comparisons=comparisons,jobs=jobs,epochs=epochs,a_results=a_results,c_results=c_results,
                training_epoch_counts={key:sum(j['epoch_count'] for j in jobs if j['task']==key) for key in 'ABC'},
                research_job_counts={key:sum(j['task']==key for j in jobs) for key in 'ABC'},
                platform_submissions=0,paid_qwen_calls=0,hidden_scores_new=False,sealed_batches_scored=False)
    replays={}
    for key in 'ABC':
        p=OUT/f'replay-{key}.json'
        if p.exists():replays[key]=read(p)
    result['replays']=replays
    result['runtime_A_confirmation']=read(OUT/'A-damped/runtime-confirmation.json')
    save(OUT/'report-data.json',result)
    print('COLLECTED',result['research_job_counts'],result['training_epoch_counts'],len(epochs),'epochs',flush=True)
    return result

if __name__=='__main__':collect()
