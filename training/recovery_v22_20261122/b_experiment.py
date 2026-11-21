"""Six cells in five preregistered B groups; all use complete-bearing holdout."""
from common import *

FOLDER=OUT/'B'
ORIGIN=ROOT/'cpu-b-rul-20261110-v1/checkpoint.npz'
ARMS=['B0','B1','B2','B3','B4_10','B4_20']


def plans():
    reports=read(ROOT/'outputs/run-report-comparison-20261121/reports.json')['reports']
    old,new=[[copy.deepcopy(t['config']['plan']) for t in report['datasets'][1]['rounds'][:4]] for report in reports]
    result={'common':old[:2], 'B0':old[2:4], 'B1':new[2:4]}
    # Explicitly reproduce the historical fallback in the negative control.
    result['B1'][1]['residual_l2']=.001
    for arm in ARMS[2:]:
        p=copy.deepcopy(new[2:4])
        for step in p:
            step.update(residual_learning_rate=.003,residual_l2=.003)
            if arm in ('B3','B4_10','B4_20'):step['short_life_tolerance']=.03
        if arm.startswith('B4'):
            p[0]['residual_branch'].update(count=int(arm.split('_')[1]),output_cap_minutes=120.,l2=.003)
        result[arm]=p
    return result


def protocol():
    model=app.backend('B').load(ORIGIN)
    tr,_,tp=dataset('B','train',model);va,_,vp=dataset('B','validation',model)
    assert not set(tr['groups']) & set(va['groups'])
    p=dict(version=22,source_parent=str(ORIGIN.relative_to(ROOT)),parent_sha256=sha(ORIGIN),
           data={k:dict(path=str(v.relative_to(ROOT)),sha256=sha(v)) for k,v in [('train',tp),('validation',vp)]},
           train_bearings=sorted(set(tr['groups'])),validation_bearings=sorted(set(va['groups'])),
           source_only_fit=True,validation='Three complete unseen bearings; all preprocessing uses official train. This is one fixed group-disjoint split, not leave-one-out CV.',
           seed_screen=42,confirmation_seeds=[42,43,44],plans=plans(),
           selection='B0 plus best two repaired arms by macro bearing RMSE among candidates with pooled RMSE/MAE <= B0 and short RMSE <=1.03*B0; if fewer feasible, report best remaining exploratory without promotion. Fixed seed42 deploy representative only if all seeds pass.',
           hidden_test_access=False,paid_calls=0,platform_submissions=0)
    path=FOLDER/'protocol.json'
    if path.exists():assert read(path)==p
    else:save(path,p)
    return p,tr,va


def run_arm(arm,seed,p,tr,va,common):
    folder=FOLDER/f'seed{seed}'/arm
    if (folder/'summary.json').exists():return read(folder/'summary.json')
    parent=common;stages=[]
    for index,base in enumerate(p['plans'][arm],3):
        parent,r=stage('B',parent,tr,va,dict(base,training_seed=seed),folder/f'round{index}')
        stages.append(r)
    model=app.backend('B').load(parent)
    result=dict(arm=arm,seed=seed,selected_checkpoint=str(parent.relative_to(ROOT)),sha256=sha(parent),
                metrics=regression('B',model,va),stages=stages,steps=model.meta['steps'])
    save(folder/'summary.json',result)
    print('B DONE',arm,seed,result['metrics']['overall'],'macro',result['metrics']['macro_group_rmse'],flush=True)
    return result


def common_parent(seed,p,tr,va):
    parent=ORIGIN
    for index,base in enumerate(p['plans']['common'],1):
        parent,_=stage('B',parent,tr,va,dict(base,training_seed=seed),FOLDER/f'seed{seed}'/'common'/f'round{index}')
    return parent


def eligible(result,baseline):
    a,b=result['metrics'],baseline['metrics']
    return all(a['overall'][k]<=b['overall'][k]+1e-9 for k in ['rmse','mae']) and a['life_ranges'][0]['rmse']<=b['life_ranges'][0]['rmse']*1.03+1e-9


def run():
    p,tr,va=protocol();common=common_parent(42,p,tr,va)
    screen=[run_arm(a,42,p,tr,va,common) for a in ARMS]
    ranked=sorted(screen[2:],key=lambda r:(not eligible(r,screen[0]),r['metrics']['macro_group_rmse']))
    shortlist=['B0']+[r['arm'] for r in ranked[:2]]
    save(FOLDER/'screening.json',dict(results=screen,shortlist=shortlist))
    results=[r for r in screen if r['arm'] in shortlist]
    for seed in [43,44]:
        common=common_parent(seed,p,tr,va)
        results.extend(run_arm(a,seed,p,tr,va,common) for a in shortlist)
    aggregate={}
    for arm in shortlist:
        rs=[r for r in results if r['arm']==arm]
        aggregate[arm]=dict(all_seeds_pass=all(eligible(r,next(b for b in results if b['arm']=='B0' and b['seed']==r['seed'])) for r in rs),
            means={k:float(np.mean([r['metrics']['overall'][k] for r in rs])) for k in ['rmse','mae']},
            stds={k:float(np.std([r['metrics']['overall'][k] for r in rs],ddof=1)) for k in ['rmse','mae']},
            macro_group_rmse=float(np.mean([r['metrics']['macro_group_rmse'] for r in rs])))
    accepted=[a for a in shortlist if aggregate[a]['all_seeds_pass']]
    winner=min(accepted,key=lambda a:aggregate[a]['macro_group_rmse'])
    save(FOLDER/'comparison.json',dict(screen=screen,confirmation=results,aggregate=aggregate,selected_arm=winner,
         selected_checkpoint=next(r['selected_checkpoint'] for r in screen if r['arm']==winner),
         hidden_scores_available=False,source_training_rows=len(tr['y']),validation_rows=len(va['y'])))
    print('B COMPLETE',winner,aggregate,flush=True)

if __name__=='__main__':run()
