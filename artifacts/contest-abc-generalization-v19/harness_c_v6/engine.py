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
        'pair_weight':0.,'late_over_weight':0.,'late_threshold':30.,'max_epochs':30,'min_epochs':6,'patience':6,'min_delta':.001,'mixup_alpha':0.,'mixup_probability':0.,'local_cycles':0.,'balance_power':0.,'augmentation_seed':0,'mixup_local_cycles':0.,'rng_streams':0,'mixup_hold_epochs':0,'mixup_decay_epochs':0,'wide_cycles':0.,'wide_probability':0.,'pair_scope':'condition','saturation_weight':0.,'residual_order':0,'freeze_backbone':0,'residual_learning_rate':.001,'residual_l2':.003,'lr_decay_epochs':0,'lr_end_ratio':1.,'condition_balance_power':0.,'late_ramp_epochs':0}
C_BASE=dict(COMMON,features='condition_sensors',hidden=64,max_epochs=48,min_epochs=10,patience=8,mixup_alpha=.1,mixup_probability=.5)
PLANS={'C':[dict(C_BASE,strategy='within_engine_condition_mixup'),
            dict(C_BASE,strategy='condition_local_lifetime_pairs',local_cycles=40.,pair_weight=.2),
            dict(C_BASE,strategy='engine_balanced_condition_mixup',balance_power=.25)]}
REFERENCES={'B':'uoqlnrvx6gsyq2b1azulh','C':'jaadcniasy19hoxndjej4'}


def runtime():return {p.name:digest(p) for p in Path(__file__).parent.glob('*.py')}


def validate(p):
    if set(p)!=set(COMMON)|{'strategy'}:raise ValueError('plan schema mismatch')
    for k in ('hidden','max_epochs','min_epochs','patience'):
        if type(p[k]) is not int or not 1<=p[k]<=128:raise ValueError('invalid '+k)
    if max(p['min_epochs'],p['patience'])>p['max_epochs']:raise ValueError('invalid early stop')
    for k in ('learning_rate','noise','dropout','l2','pair_weight','late_over_weight','late_threshold','min_delta','mixup_alpha','mixup_probability','local_cycles','balance_power','mixup_local_cycles'):
        if type(p[k]) not in (int,float) or not math.isfinite(p[k]) or p[k]<0:raise ValueError('invalid numeric plan')
    if not 0<p['learning_rate']<=.01 or p['noise']>1 or p['dropout']>=1 or p['pair_weight']>2 or p['late_over_weight']>10:raise ValueError('plan outside budget')
    if p['mixup_alpha']>1 or p['mixup_probability']>1 or p['balance_power']>.5 or p['local_cycles']>200:raise ValueError('invalid condition augmentation')
    if type(p['augmentation_seed']) is not int or not 0<=p['augmentation_seed']<=65535 or p['mixup_local_cycles']>200:raise ValueError('invalid stochastic/local trial')
    if p['rng_streams'] not in (0,1) or any(type(p[k]) is not int or not 0<=p[k]<=128 for k in ('mixup_hold_epochs','mixup_decay_epochs')):raise ValueError('invalid staged augmentation')
    if p['residual_order'] not in (0,1,2) or p['freeze_backbone'] not in (0,1) or p['pair_scope'] not in ('condition','engine'):raise ValueError('invalid mechanism')
    for k,hi in [('wide_cycles',200.),('wide_probability',1.),('saturation_weight',.1),('residual_learning_rate',.01),('residual_l2',.1),('lr_end_ratio',1.)]:
        if not isinstance(p[k],(float,int)) or not math.isfinite(p[k]) or not 0<=p[k]<=hi:raise ValueError('invalid '+k)
    if type(p['lr_decay_epochs']) is not int or not 0<=p['lr_decay_epochs']<=128 or p['lr_end_ratio']<=0 or p['residual_learning_rate']<=0:raise ValueError('invalid optimizer schedule')
    if p['freeze_backbone'] and not p['residual_order']:raise ValueError('frozen route requires residual')
    if type(p['condition_balance_power']) not in (int,float) or not math.isfinite(p['condition_balance_power']) or not 0<=p['condition_balance_power']<=.5:raise ValueError('invalid condition balance')
    if type(p['late_ramp_epochs']) is not int or not 0<=p['late_ramp_epochs']<=64:raise ValueError('invalid curriculum')
    if p['features'] not in ('none','raw_plus_signed_log','condition_sensors'):raise ValueError('unsupported transform')


def target(task):return 'validation/rmse_cycles' if task=='C' else 'validation_bearing/Bearing1_4/rmse_minutes'


def eligible(v,b,task):
    guards=['validation/rmse_minutes','validation/mae_minutes','validation_bearing/Bearing1_4/mae_minutes'] if task=='B' else ['validation/mae_cycles']
    return all(v[k]<=b[k]+1e-9 for k in guards)


def stopping(before,history,p,task):
    key=target(task);best=before[key];best_epoch=0;monitor=float('inf');last=0;reason=None;trace=[]
    for i,row in enumerate(history,1):
        if reason or row['epoch']!=i:raise ValueError('history not a prefix of training')
        v=row['metrics']['values'];score=v[key];ok=eligible(v,before,task)
        if not math.isfinite(score):raise ValueError('nonfinite metric')
        if ok and score<best:best,best_epoch=score,i
        # Recovery of a new representation may improve before surpassing its parent.
        # Observe that progress for stopping; promotion still requires the parent guards.
        if score<monitor-p['min_delta']:monitor,last=score,i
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
    job(root,state,'harness_c_v6.evaluate',['--checkpoint',checkpoint,'--train',root/'inputs/train.npz','--validation',root/'inputs/validation.npz','--task',state['task'],'--output',folder/'metrics.json'],str((folder/'evaluation.log').relative_to(root)))
    return read_json(folder/'metrics.json')


def verify(root):
    root=Path(root);s=read_json(root/'state.json')
    if s['status']!='COMPLETE' or s['runtime']!=runtime():raise ValueError('incomplete or changed runtime')
    verify_manifest(root/'inputs')
    if read_json(root/'inputs/route-evidence.json')!=s['route_evidence']:raise ValueError('route evidence changed')
    if digest(root/'baseline.npz')!=s['baseline_sha256']:raise ValueError('changed baseline')
    ancestry=read_json(root/'inputs/continuation.json')
    if ancestry['parent_sha256']!=s['baseline_sha256']:raise ValueError('continuation hash differs')
    selected='baseline.npz';metrics=read_json(root/'baseline-evaluation/metrics.json');source=None
    if metrics!=s['baseline_metrics'] or metrics['checkpoint_sha256']!=s['baseline_sha256']:raise ValueError('baseline metrics changed')
    for r in s['rounds']:
        folder=root/f"round-{r['number']:04d}";verify_manifest(folder);validate(r['plan'])
        if r!=read_json(folder/'result.json') or r['parent']!=selected or r['before']!=metrics or r['plan']!=s['plans'][r['number']-1]:raise ValueError('round lineage differs')
        if s.get('adaptive'):
            from .router import next_plan
            prefix=dict(s,rounds=s['rounds'][:r['number']-1],router_decisions=s['router_decisions'][:r['number']-1],selected_metrics=metrics)
            expected,decision=next_plan(prefix,Model.load(root/selected).meta)
            if expected!=r['plan'] or decision!=s['router_decisions'][r['number']-1]:raise ValueError('route replay differs')
        stop=stopping(metrics['values'],r['history'],r['plan'],s['task'])
        if stop!=r['stop'] or not stop['stop_reason']:raise ValueError('stopping replay differs')
        if sorted(p.name for p in folder.glob('epoch-*'))!=[f'epoch-{i:04d}' for i in range(1,len(r['history'])+1)]:raise ValueError('extra epochs')
        parent=Model.load(root/selected);prev=parent
        for h in r['history']:
            ep=folder/f"epoch-{h['epoch']:04d}";m=Model.load(ep/'checkpoint.npz');t=read_json(ep/'training.json')
            prior=root/selected if h['epoch']==1 else folder/f"epoch-{h['epoch']-1:04d}/checkpoint.npz"
            if t['parent_sha256']!=digest(prior) or t['checkpoint_sha256']!=digest(ep/'checkpoint.npz') or h['metrics']!=read_json(ep/'metrics.json') or h['metrics']['checkpoint_sha256']!=digest(ep/'checkpoint.npz'):raise ValueError('checkpoint/evaluation hashes differ')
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
            batches=math.ceil(s['data']['train']['rows']/m.meta['batch_size'])
            if m.meta.get('residual_state')!=initial.meta.get('residual_state'):raise ValueError('residual statistics changed')
            if m.meta.get('residual_state'):
                if m.meta['residual_steps']!=initial.meta['residual_steps']+h['epoch']*batches or m.meta['backbone_steps']!=initial.meta['backbone_steps']+(1-r['plan']['freeze_backbone'])*h['epoch']*batches:raise ValueError('optimizer ages differ')
                if r['plan']['freeze_backbone']:
                    for group in ('params','first','second'):
                        for k,v in getattr(initial,group).items():
                            if k!='residual_w' and not np.array_equal(v,getattr(m,group)[k]):raise ValueError('frozen backbone changed')
            from .worker import learning_rate
            if m.meta['learning_rate']!=learning_rate(r['plan'],h['epoch']):raise ValueError('learning-rate schedule differs')
            if m.meta.get('augmentation_epoch_origin')!=initial.meta.get('augmentation_epoch_origin'):raise ValueError('augmentation phase origin changed')
            if m.meta['hidden']!=initial.meta['hidden'] or m.meta.get('condition_state')!=initial.meta.get('condition_state') or not np.array_equal(m.mean,initial.mean) or not np.array_equal(m.scale,initial.scale):raise ValueError('frozen feature state changed')
            prev=m
        accepted=stop['best_score']<metrics['values'][target(s['task'])]-r['plan']['min_delta']
        if accepted:
            selected=f"round-{r['number']:04d}/epoch-{stop['best_epoch']:04d}/checkpoint.npz";metrics=r['history'][stop['best_epoch']-1]['metrics']
        if r['status']!=('ACCEPTED' if accepted else 'REJECTED') or r['selected']!=selected or r['after']!=metrics:raise ValueError('selection differs')
    if selected!=s['selected'] or metrics!=s['selected_metrics']:raise ValueError('final selection differs')
    return s


def run(output,task,plans=None):
    root=Path(output).resolve();adaptive=plans is None;plans=[dict(COMMON,strategy='pending_router') for _ in range(3)] if adaptive else plans
    if task!='C':raise ValueError('C router only')
    for p in plans:validate(p)
    if root.exists():return verify(root)
    root.mkdir(parents=True)
    with run_lock(root):
        package=ROOT/('cpu-c-guide-20261110-v1' if task=='C' else 'cpu-b-rul-20261110-v1');report=read_json(package/'training.json')
        inputs=root/'inputs';inputs.mkdir();origin=package/'checkpoint.npz'
        if digest(origin)!=report['checkpoint_sha256']:raise ValueError('original checkpoint differs')
        ancestry={'original_checkpoint_sha256':digest(origin),'imported_trained_weights':False}
        if task=='C':
            from harness_c_v5.engine import verify as previous_verify
            previous_root=ROOT/'runs/harness/c-routed-v5';previous=previous_verify(previous_root)
            origin=previous_root/previous['selected']
            ancestry.update(source_run=str(previous_root),source_state_sha256=digest(previous_root/'state.json'),source_metrics=previous['selected_metrics'])
        if task=='B':
            from harness_b_v5.engine import verify as previous_verify
            previous_root=ROOT/'runs/harness/b-feedback-v5';previous=previous_verify(previous_root);origin=previous_root/previous['selected']
            ancestry.update(source_run=str(previous_root),source_state_sha256=digest(previous_root/'state.json'),source_metrics=previous['selected_metrics'])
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
        from .router import historical_evidence
        route_evidence=historical_evidence();write_json(inputs/'route-evidence.json',route_evidence)
        for item in route_evidence['history']:
            if any(item[split+'_sha256']!=data[split]['source_sha256'] for split in ('train','validation')):raise ValueError('historical comparison uses different data')
        write_json(inputs/'manifest.json',manifest(inputs))
        s={'status':'RUNNING','task':task,'profile':task+'-Harness','runtime':runtime(),'plans':plans,'data':data,'jobs':[],'rounds':[],
           'adaptive':adaptive,'router_decisions':[],'route_evidence':route_evidence,'selected':'baseline.npz','baseline_sha256':digest(origin),'original_checkpoint_sha256':ancestry['original_checkpoint_sha256'],'imported_trained_weights':False,'hidden_test_verified':False}
        write_json(root/'state.json',s)
        try:
            metrics=evaluate(root,s,root/'baseline.npz',root/'baseline-evaluation');s['baseline_metrics']=metrics
            for number,p in enumerate(plans,1):
                if adaptive:
                    from .router import next_plan
                    p,decision=next_plan(s,Model.load(root/s['selected']).meta);validate(p);s['plans'][number-1]=p;s['router_decisions'].append(decision)
                    print('ROUTE '+str(number)+' '+decision['family']+' '+str(decision['classification']),flush=True)
                folder=root/f'round-{number:04d}';folder.mkdir();write_json(folder/'plan.json',p);parent=s['selected'];before=metrics;history=[];started=time.monotonic()
                for epoch in range(1,p['max_epochs']+1):
                    ep=folder/f'epoch-{epoch:04d}';prior=root/parent if epoch==1 else folder/f'epoch-{epoch-1:04d}/checkpoint.npz'
                    args=['--parent',prior,'--source',inputs/'train.npz','--output',ep,'--plan',folder/'plan.json']+(['--first'] if epoch==1 else [])
                    job(root,s,'harness_c_v6.worker',args,str((folder/f'train-{epoch:04d}.log').relative_to(root)))
                    measured=evaluate(root,s,ep/'checkpoint.npz',ep);history.append({'epoch':epoch,'metrics':measured});write_json(folder/'history.json',history)
                    stop=stopping(before['values'],history,p,task)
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
