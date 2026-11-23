"""Local B/C continuation informed by the refreshed remote evidence, with early stop."""
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import numpy as np
from .model import Model
from .dataset import cache,load
from .worker import migrate
from .storage import read_json,write_json,digest,manifest,verify_manifest,run_lock
ROOT=Path(__file__).resolve().parents[1]
SNAPSHOT=ROOT/'synced/remote-20261117-r1'
COMMON={'learning_rate':.001,'noise':.01,'dropout':.01,'l2':.0003,'features':'none','hidden':32,
        'pair_weight':0.,'late_over_weight':0.,'late_threshold':30.,'max_epochs':30,'min_epochs':6,'patience':6,'min_delta':.001,
        'balance_power':0.,'saturation_weight':0.,'migration_seed':0,'aux_weight':0.,'consistency_weight':0.,'mixup_alpha':0.,'mixup_probability':0.,'pair_local_fraction':0.,'mixup_local_fraction':0.,'pair_wide_fraction':0.,'pair_wide_probability':0.,'tail_mixup_scale':1.,'mixup_decay_epochs':0,'mixup_end_probability':0.,'tail_anchor_weight':0.,'phase_isolated':0,'pair_local_minutes':0.,'pair_wide_minutes':0.,'freeze_encoder':0,'distill_weight':0.,'projected_tail_weight':0.,'group_mean_weight':0.,'huber_delta':0.,'rbf_centers':0,'freeze_backbone':0,'rbf_learning_rate':.003,'rbf_l2':.001}
PLANS={
 'C':[dict(COMMON,strategy='remote_continuation_control',max_epochs=20),
      dict(COMMON,strategy='remote_condition_expansion',features='condition_sensors',hidden=64,max_epochs=40),
      dict(COMMON,strategy='remote_engine_pair',features='condition_sensors',hidden=96,pair_weight=.3,l2=.00003,max_epochs=40)],
 'B':[dict(COMMON,strategy='remote_bearing_pair64',hidden=64,pair_weight=.2,late_threshold=240.,noise=.03,dropout=.05,l2=.003),
      dict(COMMON,strategy='remote_bearing_pair96',hidden=96,pair_weight=.5,late_threshold=240.,noise=.03,dropout=.05,l2=.003),
      dict(COMMON,strategy='remote_log_late_pair',features='raw_plus_signed_log',hidden=128,pair_weight=.5,late_threshold=240.,late_over_weight=3.,noise=.03,dropout=.05,l2=.003)]}
REFERENCES={'B':'uoqlnrvx6gsyq2b1azulh','C':'jaadcniasy19hoxndjej4'}


def runtime():return {p.name:digest(p) for p in Path(__file__).parent.glob('*.py')}


def validate(p):
    if set(p)!=set(COMMON)|{'strategy'}:raise ValueError('plan schema mismatch')
    for k in ('hidden','max_epochs','min_epochs','patience'):
        if type(p[k]) is not int or not 1<=p[k]<=(128 if k=='hidden' else 256):raise ValueError('invalid '+k)
    if max(p['min_epochs'],p['patience'])>p['max_epochs']:raise ValueError('invalid early stop')
    for k in ('learning_rate','noise','dropout','l2','pair_weight','late_over_weight','late_threshold','min_delta','balance_power','saturation_weight','aux_weight','consistency_weight','mixup_alpha','mixup_probability','pair_local_fraction','mixup_local_fraction','pair_wide_fraction','pair_wide_probability','tail_mixup_scale','mixup_end_probability','tail_anchor_weight','pair_local_minutes','pair_wide_minutes','distill_weight','projected_tail_weight','group_mean_weight','huber_delta'):
        if type(p[k]) not in (int,float) or not math.isfinite(p[k]) or p[k]<0:raise ValueError('invalid numeric plan')
    if not 0<p['learning_rate']<=.01 or p['noise']>1 or p['dropout']>=1 or p['pair_weight']>2 or p['late_over_weight']>10:raise ValueError('plan outside budget')
    if p['features'] not in ('none','raw_plus_signed_log','condition_sensors','raw_log_physics'):raise ValueError('unsupported transform')
    if p['consistency_weight']>1 or p['mixup_alpha']>1 or p['mixup_probability']>1 or p['pair_local_fraction']>1:raise ValueError('invalid augmentation objective')
    if type(p['mixup_decay_epochs']) is not int or not 0<=p['mixup_decay_epochs']<=256:raise ValueError('invalid mixup schedule')
    if any(p[k]>1 for k in ('mixup_local_fraction','pair_wide_fraction','pair_wide_probability','tail_mixup_scale','mixup_end_probability')):raise ValueError('invalid local augmentation')
    if p['tail_anchor_weight']>1 or type(p['phase_isolated']) is not int or p['phase_isolated'] not in (0,1) or max(p['pair_local_minutes'],p['pair_wide_minutes'])>720:raise ValueError('invalid tail intervention')
    if type(p['freeze_encoder']) is not int or p['freeze_encoder'] not in (0,1) or p['distill_weight']>2:raise ValueError('invalid representation preservation')
    if p['projected_tail_weight']>1 or p['group_mean_weight']>1 or p['huber_delta']>2:raise ValueError('invalid conflict objective')
    if type(p['rbf_centers']) is not int or p['rbf_centers'] not in (0,8,16,24) or p['freeze_backbone'] not in (0,1):raise ValueError('invalid residual architecture')
    if not 0<p['rbf_learning_rate']<=.01 or not 0<=p['rbf_l2']<=.1:raise ValueError('invalid residual optimizer')
    if p['rbf_centers'] and any(p[k] for k in ('consistency_weight','distill_weight','tail_anchor_weight','projected_tail_weight')):raise ValueError('unsupported residual auxiliary objective')
    if p['aux_weight']>.1:raise ValueError('invalid auxiliary coefficient')
    if not 0<=p['balance_power']<=.5 or p['saturation_weight']>.1 or type(p['migration_seed']) is not int or not 0<=p['migration_seed']<=65535:raise ValueError('invalid route regularizer')


def target(task):return 'validation/rmse_cycles' if task=='C' else 'validation_bearing/Bearing2_4/rmse_minutes'


def eligible(v,b,task):
    from .router import recommend
    return recommend(v,b)


def stopping(before,history,p,task):
    key=target(task);best=before[key];best_epoch=0;monitor=best;last=0;reason=None;trace=[]
    for i,row in enumerate(history,1):
        if reason or row['epoch']!=i:raise ValueError('history not a prefix of training')
        v=row['metrics']['values'];score=v[key];ok=eligible(v,before,task)
        if not math.isfinite(score):raise ValueError('nonfinite metric')
        if ok and score<best:best,best_epoch=score,i
        if ok and score<monitor-p['min_delta']:monitor,last=score,i
        trace.append({'epoch':i,'eligible':ok,'score':score})
        if i>=p['min_epochs'] and i-last>=p['patience']:reason='patience_exhausted'
        elif i==p['max_epochs']:reason='max_epochs'
    return {'best_epoch':best_epoch,'best_score':best,'executed_epochs':len(history),'stop_reason':reason,'trace':trace}


def job(root,state,module,args,log):
    if sum(j['seconds'] for j in state['jobs'])>=3600:raise RuntimeError('process budget exhausted')
    env=dict(os.environ,BASELINE_CPU_THREADS='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONUTF8='1')
    argv=[sys.executable,'-m',module,*map(str,args)];start=time.monotonic()
    r=subprocess.run(argv,cwd=ROOT,env=env,capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=600)
    (root/log).write_text(r.stdout+r.stderr,encoding='utf-8');state['jobs'].append({'argv':argv,'seconds':time.monotonic()-start,'returncode':r.returncode,'log':log});write_json(root/'state.json',state)
    if r.returncode:raise RuntimeError('worker failed: '+str(root/log))


def evaluate(root,state,checkpoint,folder):
    folder.mkdir(parents=True,exist_ok=True)
    job(root,state,'harness_b_router_v17.evaluate',['--checkpoint',checkpoint,'--train',root/'inputs/train.npz','--validation',root/'inputs/validation.npz','--task',state['task'],'--output',folder/'metrics.json'],str((folder/'evaluation.log').relative_to(root)))
    return read_json(folder/'metrics.json')


def verify(root):
    root=Path(root);s=read_json(root/'state.json')
    if s['status']!='COMPLETE' or s['runtime']!=runtime():raise ValueError('incomplete or changed runtime')
    verify_manifest(root/'inputs')
    if digest(root/'baseline.npz')!=s['baseline_sha256']:raise ValueError('changed baseline')
    ancestry=read_json(root/'inputs/continuation.json')
    if ancestry['diagnosis']!=s['diagnosis']:raise ValueError('diagnosis changed')
    if ancestry['route_evidence']!=s['route_evidence']:raise ValueError('route evidence changed')
    if ancestry['parent_sha256']!=s['baseline_sha256'] or ancestry['protection_metrics']!=s['protection_metrics'] or ancestry['initial_frontier_plan']!=s['initial_frontier_plan'] or ancestry['inherited_decisions']!=s['inherited_decisions']:raise ValueError('inherited route/protection evidence changed')
    if digest(root/'recommended-baseline.npz')!=ancestry['recommended_checkpoint_sha256']:raise ValueError('inherited recommendation checkpoint changed')
    selected='baseline.npz';metrics=read_json(root/'baseline-evaluation/metrics.json');source=None
    if metrics!=s['baseline_metrics'] or metrics['checkpoint_sha256']!=s['baseline_sha256']:raise ValueError('baseline metrics changed')
    for r in s['rounds']:
        folder=root/f"round-{r['number']:04d}";verify_manifest(folder);validate(r['plan'])
        if r!=read_json(folder/'result.json') or r['parent']!=selected or r['before']!=metrics or r['plan']!=s['plans'][r['number']-1]:raise ValueError('round lineage differs')
        if s.get('adaptive'):
            from .router import next_plan
            prefix=dict(s,rounds=s['rounds'][:r['number']-1],router_decisions=s['router_decisions'][:r['number']-1],selected_metrics=metrics)
            expected_plan,decision=next_plan(prefix,Model.load(root/selected).meta)
            if r['plan']!=expected_plan or s['router_decisions'][r['number']-1]!=decision:raise ValueError('validation-led route replay differs')
        stop=stopping(metrics['values'],r['history'],r['plan'],s['task'])
        if stop!=r['stop'] or not stop['stop_reason']:raise ValueError('stopping replay differs')
        if sorted(p.name for p in folder.glob('epoch-*'))!=[f'epoch-{i:04d}' for i in range(1,len(r['history'])+1)]:raise ValueError('extra epochs')
        parent=Model.load(root/selected);prev=parent
        for h in r['history']:
            ep=folder/f"epoch-{h['epoch']:04d}";m=Model.load(ep/'checkpoint.npz');t=read_json(ep/'training.json')
            prior=root/selected if h['epoch']==1 else folder/f"epoch-{h['epoch']-1:04d}/checkpoint.npz"
            if t['parent_sha256']!=digest(prior) or t['checkpoint_sha256']!=digest(ep/'checkpoint.npz') or h['metrics']!=read_json(ep/'metrics.json') or h['metrics']['checkpoint_sha256']!=digest(ep/'checkpoint.npz'):raise ValueError('checkpoint/evaluation hashes differ')
            if t['teacher_sha256']!=digest(root/r['parent']):raise ValueError('training teacher differs')
            if r['plan']['freeze_encoder']:
                for group in ('params','first','second'):
                    for k in ('w1','b1'):
                        if not np.array_equal(getattr(m,group)[k],getattr(parent,group)[k]):raise ValueError('frozen encoder changed')
            if t['train_sha256']!=s['data']['train']['source_sha256'] or t['cache_sha256']!=s['data']['train']['cache_sha256'] or t['plan']!=r['plan'] or t['optimizer_reset']:raise ValueError('source/plan differs')
            if m.meta['steps']!=prev.meta['steps']+math.ceil(s['data']['train']['rows']/prev.meta['batch_size']) or m.meta['epochs']!=prev.meta['epochs']+1:raise ValueError('optimizer counters differ')
            for k in ('target_mean','target_scale','seed','batch_size'):
                if m.meta[k]!=parent.meta[k]:raise ValueError('fixed metadata changed')
            if h['epoch']==1:
                if source is None:source=load(root/'inputs/train.npz')['x']
                expected=Model.load(root/selected);migrate(expected,source,r['plan']);initial=Model.load(ep/'initial_checkpoint.npz')
                if initial.meta!=expected.meta:raise ValueError('initial metadata differs')
                for name in ('params','first','second'):
                    for k,v in getattr(expected,name).items():
                        if not np.array_equal(v,getattr(initial,name)[k]):raise ValueError('old state or migration differs')
                if not np.array_equal(initial.mean,expected.mean) or not np.array_equal(initial.scale,expected.scale):raise ValueError('migration statistics differ')
            if m.meta.get('auxiliary_stage') and m.meta['auxiliary_steps']!=initial.meta['auxiliary_steps']+(1-r['plan']['freeze_backbone'])*h['epoch']*math.ceil(s['data']['train']['rows']/m.meta['batch_size']):raise ValueError('auxiliary optimizer age differs')
            if m.meta.get('rbf_state')!=initial.meta.get('rbf_state'):raise ValueError('source gates changed')
            if m.meta.get('rbf_state'):
                batches=math.ceil(s['data']['train']['rows']/m.meta['batch_size'])
                if m.meta['rbf_steps']!=initial.meta['rbf_steps']+h['epoch']*batches or m.meta['backbone_steps']!=initial.meta['backbone_steps']+(1-r['plan']['freeze_backbone'])*h['epoch']*batches:raise ValueError('residual optimizer age differs')
                if r['plan']['freeze_backbone']:
                    for group in ('params','first','second'):
                        for k,v in getattr(parent,group).items():
                            if k!='rbf_w' and not np.array_equal(v,getattr(m,group)[k]):raise ValueError('frozen backbone changed')
            if m.meta.get('augmentation_epoch_origin')!=initial.meta.get('augmentation_epoch_origin'):raise ValueError('augmentation schedule origin changed')
            if m.meta['hidden']!=initial.meta['hidden'] or m.meta.get('condition_state')!=initial.meta.get('condition_state') or not np.array_equal(m.mean,initial.mean) or not np.array_equal(m.scale,initial.scale):raise ValueError('frozen feature state changed')
            prev=m
        accepted=stop['best_score']<metrics['values'][target(s['task'])]-r['plan']['min_delta']
        if accepted:
            selected=f"round-{r['number']:04d}/epoch-{stop['best_epoch']:04d}/checkpoint.npz";metrics=r['history'][stop['best_epoch']-1]['metrics']
        if r['status']!=('ACCEPTED' if accepted else 'REJECTED') or r['selected']!=selected or r['after']!=metrics:raise ValueError('selection differs')
    if selected!=s['selected'] or metrics!=s['selected_metrics']:raise ValueError('final selection differs')
    from .router import recommend
    recommendations=[(f"round-{r['number']:04d}/epoch-{h['epoch']:04d}/checkpoint.npz",h['metrics'],r['plan']['min_delta']) for r in s['rounds'] for h in r['history'] if eligible(h['metrics']['values'],r['before']['values'],s['task']) and recommend(h['metrics']['values'],s['protection_metrics']['values'])]
    picked,recommended='recommended-baseline.npz',s['initial_recommended_metrics']
    if recommended['checkpoint_sha256']!=digest(root/picked):raise ValueError('inherited recommendation changed')
    for path,m,delta in recommendations:
        if m['values'][target(s['task'])]<recommended['values'][target(s['task'])]-delta:picked,recommended=path,m
    if picked!=s['recommended_selected'] or recommended!=s['recommended_metrics']:raise ValueError('recommended checkpoint replay differs')
    return s


def run(output,task,plans=None):
    root=Path(output).resolve();adaptive=plans is None;plans=[dict(COMMON,strategy='pending_router_decision') for _ in range(3)] if adaptive else plans
    if task!='B':raise ValueError('this router is for B only')
    for p in plans:validate(p)
    if root.exists():return verify(root)
    root.mkdir(parents=True)
    with run_lock(root):
        package=ROOT/('cpu-c-guide-20261110-v1' if task=='C' else 'cpu-b-rul-20261110-v1');report=read_json(package/'training.json')
        inputs=root/'inputs';inputs.mkdir();origin=package/'checkpoint.npz'
        if digest(origin)!=report['checkpoint_sha256']:raise ValueError('original checkpoint differs')
        ancestry={'original_checkpoint_sha256':digest(origin),'imported_trained_weights':False}
        if task=='B':
            from harness_b_router_v16.engine import verify as previous_verify
            previous_root=ROOT/'runs/harness/b-routed-v16';previous=previous_verify(previous_root);origin=previous_root/previous['recommended_selected']
            ancestry.update(source_run=str(previous_root),source_state_sha256=digest(previous_root/'state.json'),source_metrics=previous['recommended_metrics'],parent_selection='best Bearing2_4 validation RMSE with nonregressing overall and Bearing1_4 metrics',previous_exploration_metrics=previous['selected_metrics'])
            recommended_source=previous_root/previous['recommended_selected'];shutil.copy2(recommended_source,root/'recommended-baseline.npz')
            ancestry.update(recommended_checkpoint_sha256=digest(recommended_source),protection_metrics=previous['recommended_metrics'])
            parent_round=next((r for r in previous['rounds'] if previous['recommended_selected'].startswith(f"round-{r['number']:04d}/")),None)
            initial_frontier_plan=parent_round['plan'] if parent_round else previous['initial_frontier_plan']
            inherited_decisions=[];excluded_confounded=previous.get('excluded_confounded',[])
            for d in previous.get('inherited_decisions',[])+previous['router_decisions']:
                inherited_decisions.append(dict(d,context={**d['context'],'auxiliary':d['context'].get('auxiliary',False)}))
            ancestry['route_evidence']=dict(previous['route_evidence'],continuation_source_state_sha256=digest(previous_root/'state.json'))
            ancestry['diagnosis']=dict(previous['diagnosis'],continuation_source_state_sha256=digest(previous_root/'state.json'),current_parent_checkpoint_sha256=digest(origin),bearing2_bias=previous['recommended_metrics']['values']['validation_bearing/Bearing2_4/bias_minutes'])
            ancestry.update(initial_frontier_plan=initial_frontier_plan,inherited_decisions=inherited_decisions,excluded_confounded=excluded_confounded)
        shutil.copy2(origin,root/'baseline.npz');ancestry['parent_sha256']=digest(origin);write_json(inputs/'continuation.json',ancestry)
        model=Model.load(origin);data={}
        for split in ('train','validation'):
            src=package/f'public/{split}.jsonl'
            if digest(src)!=report[split+'_sha256']:raise ValueError('dataset hash differs')
            shutil.copy2(src,inputs/(split+'.jsonl'));data[split]=cache(src,inputs/(split+'.npz'),task,model.meta.get('raw_paths',model.meta['paths']))
        if set(data['train']['groups'])&set(data['validation']['groups']):raise ValueError('physical-unit leakage')
        reference=SNAPSHOT/task/'experiments'/REFERENCES[task]
        for name in ('metadata.json','summary.json','metric-keys.json'):shutil.copy2(reference/name,inputs/('reference-'+name))
        write_json(inputs/'remote-inventory.json',read_json(SNAPSHOT/task/'inventory.json'))
        ref=read_json(inputs/'reference-metadata.json')['config']
        for split in ('train','validation'):
            if ref.get(split+'_sha256')!=data[split]['source_sha256']:raise ValueError('reference dataset differs')
        write_json(inputs/'manifest.json',manifest(inputs))
        s={'status':'RUNNING','task':task,'profile':task+'-Harness','runtime':runtime(),'plans':plans,'data':data,'jobs':[],'rounds':[],
           'adaptive':adaptive,'router_decisions':[],'recommended_selected':'recommended-baseline.npz','selected':'baseline.npz','baseline_sha256':digest(origin),'original_checkpoint_sha256':ancestry['original_checkpoint_sha256'],'imported_trained_weights':False,'hidden_test_verified':False,
           'diagnosis':ancestry['diagnosis'],'route_evidence':ancestry['route_evidence'],'protection_metrics':ancestry['protection_metrics'],'initial_frontier_plan':initial_frontier_plan,'inherited_decisions':inherited_decisions,'excluded_confounded':excluded_confounded}
        write_json(root/'state.json',s)
        try:
            metrics=evaluate(root,s,root/'baseline.npz',root/'baseline-evaluation');s['baseline_metrics']=metrics
            recommended=evaluate(root,s,root/'recommended-baseline.npz',root/'recommended-baseline-evaluation');s['recommended_metrics']=recommended;s['initial_recommended_metrics']=recommended
            for number,p in enumerate(plans,1):
                if adaptive:
                    from .router import next_plan
                    p,decision=next_plan(s,Model.load(root/s['selected']).meta);validate(p);s['plans'][number-1]=p;s['router_decisions'].append(decision)
                    print('ROUTE '+str(number)+' '+decision['family'],flush=True)
                folder=root/f'round-{number:04d}';folder.mkdir();write_json(folder/'plan.json',p);parent=s['selected'];before=metrics;history=[];started=time.monotonic()
                for epoch in range(1,p['max_epochs']+1):
                    ep=folder/f'epoch-{epoch:04d}';prior=root/parent if epoch==1 else folder/f'epoch-{epoch-1:04d}/checkpoint.npz'
                    args=['--parent',prior,'--source',inputs/'train.npz','--teacher',root/parent,'--output',ep,'--plan',folder/'plan.json']+(['--first'] if epoch==1 else [])
                    job(root,s,'harness_b_router_v17.worker',args,str((folder/f'train-{epoch:04d}.log').relative_to(root)))
                    measured=evaluate(root,s,ep/'checkpoint.npz',ep);history.append({'epoch':epoch,'metrics':measured});write_json(folder/'history.json',history)
                    stop=stopping(before['values'],history,p,task)
                    from .router import recommend
                    if eligible(measured['values'],before['values'],task) and recommend(measured['values'],s['protection_metrics']['values']) and measured['values'][target(task)]<s['recommended_metrics']['values'][target(task)]-p['min_delta']:
                        s['recommended_selected']=(ep/'checkpoint.npz').relative_to(root).as_posix();s['recommended_metrics']=measured
                    if stop['stop_reason']:break
                accepted=stop['best_score']<before['values'][target(task)]-p['min_delta']
                if accepted:s['selected']=f"round-{number:04d}/epoch-{stop['best_epoch']:04d}/checkpoint.npz";metrics=history[stop['best_epoch']-1]['metrics']
                r={'number':number,'plan':p,'parent':parent,'before':before,'history':history,'stop':stop,'status':'ACCEPTED' if accepted else 'REJECTED','after':metrics,'selected':s['selected'],'seconds':time.monotonic()-started}
                write_json(folder/'result.json',r);write_json(folder/'manifest.json',manifest(folder));s['rounds'].append(r);s['selected_metrics']=metrics;write_json(root/'state.json',s)
                print(f"{task} round={number} epochs={len(history)} best={stop['best_epoch']} {r['status']} score={metrics['values'][target(task)]:.9f}",flush=True)
            s['status']='COMPLETE';write_json(root/'state.json',s)
        except BaseException as exc:
            s.update(status='FAILED',error=repr(exc));write_json(root/'state.json',s);raise
    return verify(root)
