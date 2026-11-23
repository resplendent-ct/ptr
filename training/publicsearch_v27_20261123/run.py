"""Bounded real ABC continuation with FLAML CFO; no model API or hidden labels."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
import argparse, copy, hashlib, json, sys, time, zipfile
from pathlib import Path
import numpy as np

REPO=Path(__file__).resolve().parents[2]
PKG=REPO/'artifacts/contest-abc-publicsearch-v27'
sys.path[:0]=[str(PKG),str(PKG/'official-sdk')]
import contest_submission as app

PACKS={'A':'cpu-a-guide-20261110-v1','B':'cpu-b-rul-20261110-v1','C':'cpu-c-guide-20261110-v1'}
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def save(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(v,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf-8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def compatible(model,plan):
    if model.meta.get('source_quantile_trees') and any(plan.get(k,0) for k in
        ('pair_weight','mixup_alpha','consistency_weight','aux_weight','freeze_backbone','freeze_encoder','distill_weight','tail_anchor_weight','projected_tail_weight','group_mean_weight')):
        return False
    if model.meta.get('residual_branch') and any(plan.get(k,0) for k in ('mixup_alpha','consistency_weight','freeze_backbone','freeze_encoder')):
        return False
    return True
def subset(d,mask):
    return {k:(v[mask] if isinstance(v,np.ndarray) and len(v)==len(d['y']) else v) for k,v in d.items()}
def cls(y,p):
    cm=np.zeros((6,6),int);np.add.at(cm,(y,p.argmax(1)),1)
    support=cm.sum(1);counts=cm.sum(0)
    precision=np.divide(np.diag(cm),counts,out=np.zeros(6),where=counts>0)
    recall=np.divide(np.diag(cm),support,out=np.zeros(6),where=support>0)
    f1=np.divide(2*np.diag(cm),counts+support,out=np.zeros(6),where=counts+support>0)
    return dict(accuracy=float(np.trace(cm)/cm.sum()),macro_f1=float(f1.mean())),(precision,recall,f1,support,counts)
def reg(y,p):
    e=p-y;return dict(rmse=float(np.sqrt(np.mean(e*e))),mae=float(abs(e).mean()),bias=float(e.mean()))

def data(root,key,model,source=False):
    ds={};evidence={}
    for split in ('train','validation'):
        p=root/PACKS[key]/'public'/f'{split}.jsonl'
        rows=[json.loads(x) for x in p.read_text(encoding='utf-8').splitlines() if x.strip()]
        d=app.rows_data(rows,model)
        d['labels']=np.asarray([r.get('meta',{}).get('bearing' if key=='B' else 'source_subset','unknown') for r in rows])
        if key=='A':d['labels']=np.full(len(rows),'batch1' if split=='train' else 'batch2')
        ds[split]=d;evidence[split]=dict(sha256=sha(p),rows=len(rows))
    assert set(ds['train']['ids']).isdisjoint(ds['validation']['ids'])
    if key=='A' and source:
        archive=root/'runs/harness/integrated-v27/data/uci224-source-retry.zip'
        with zipfile.ZipFile(archive) as z:
            assert z.testzip() is None
            def batch(b):
                rows=[s.split() for s in z.read(f'Dataset/batch{b}.dat').decode().splitlines()]
                return dict(x=np.asarray([[float(t.split(':')[1]) for t in r[1:]] for r in rows]),y=np.asarray([int(r[0])-1 for r in rows]))
            for b,split in ((1,'train'),(2,'validation')):
                raw=batch(b);actual=ds[split]
                assert np.array_equal(actual['x'],raw['x']) and np.array_equal(actual['y'],raw['y']), 'UCI schema/order/label mismatch'
            for b in range(3,10):
                raw=batch(b);h=np.asarray([int(hashlib.sha256(np.asarray(x,dtype='<f8').tobytes()).hexdigest()[:16],16)/2**64 for x in raw['x']])
                for split,mask in [('train',h<.32),('validation',(h>=.32)&(h<.40))]:
                    d=ds[split]
                    for k in ('x','y'):d[k]=np.concatenate([d[k],raw[k][mask]])
                    d['labels']=np.concatenate([d['labels'],np.full(mask.sum(),f'batch{b}')])
        trainhash={hashlib.sha256(np.asarray(x,dtype='<f8').tobytes()).hexdigest() for x in ds['train']['x']}
        valhash={hashlib.sha256(np.asarray(x,dtype='<f8').tobytes()).hexdigest() for x in ds['validation']['x']}
        assert not trainhash.intersection(valhash),'Cross-split duplicate features'
        evidence['external']=dict(sha256=sha(archive),source='https://archive.ics.uci.edu/dataset/224/gas+sensor+array+drift+dataset',train_threshold=.32,validation_end=.40,batches=list(range(3,10)),batch10_used=False)
    evidence['actual_rows']={k:len(v['y']) for k,v in ds.items()}
    return ds,evidence

def metric_values(key,m,ds):
    values={'progress/epoch':m.meta['epochs'],'progress/optimizer_steps':m.meta['steps']}
    if key=='A':
        train=ds['train'];val=ds['validation'];direct=m.predict(train['x'])
        # Exclude exact retrieval references, not a claim of refitting every fitted expert.
        if m.meta.get('gas_pair'):
            import gas_pair
            original=gas_pair.scores
            def scores(z,model,**kw):
                kw['exclude_matches']=True;return original(z,model,**kw)
            gas_pair.scores=scores
            try:loo=m.predict(train['x'])
            finally:gas_pair.scores=original
        else:loo=direct
        for prefix,p,y in [('train',loo,train['y']),('train_direct',direct,train['y']),('validation',m.predict(val['x']),val['y'])]:
            metric,details=cls(y,p)
            values.update({prefix+'/'+k:v for k,v in metric.items()})
            if prefix=='validation':
                for i,label in enumerate(m.meta['classes']):
                    for k,a in zip(('precision','recall','f1','support','predicted_count'),details):values[f'validation_class/{label}/{k}']=float(a[i])
        state=m.meta.get('gas_pair',{})
        values.update({'adapter/temperature':float(state.get('temperature',1.)),'adapter/strength':float(state.get('strength',0.)),
                       'adapter/fusion_mix':0.}) # legacy convex adapter absent, explicitly disabled
        from gas_pair import softmax
        p=softmax(m.forward(m.normalized(train['x']))[1])
        values['train/parent_loss']=float(-np.log(np.maximum(p[np.arange(len(p)),train['y']],1e-300)).mean())
    else:
        unit='minutes' if key=='B' else 'cycles'
        for split,d in ds.items():
            p=m.predict(d['x'])
            groups={split:np.ones(len(p),bool)}
            for label in np.unique(d['labels']):groups[f'{split}_{"bearing" if key=="B" else "subset"}/{label}']=d['labels']==label
            if key=='C':groups[split+'_late_le30']=d['y']<=30
            for prefix,mask in groups.items():
                if mask.any():values.update({f'{prefix}/{k}_{unit}':v for k,v in reg(d['y'][mask],p[mask]).items()})
        if key=='C':values['train/learning_rate']=m.meta['learning_rate']
    return values

def selector_for(key,parent,ds):
    v=ds['validation'];groups={str(g):subset(v,v['labels']==g) for g in np.unique(v['labels'])}
    reference={g:app.measure(key,parent,d) for g,d in groups.items()}
    def select(m,overall):
        by={g:app.measure(key,m,d) for g,d in groups.items()}
        if key=='A':
            # Equal domains plus worst domain; Batch2 protected, no hidden/test rows.
            scores=[x['macro_f1'] for x in by.values()]
            score=.5*float(np.mean(scores))+.5*min(scores)
            old=by['batch2'];ref=reference['batch2']
            allowed=old['accuracy']>=ref['accuracy']-.002 and old['macro_f1']>=ref['macro_f1']-.003
        elif key=='B':
            score=-overall['mae']
            allowed=all(by[g][k]<=reference[g][k]+1e-9 for g in ('Bearing1_4','Bearing2_4') for k in ('rmse','mae'))
        else:score=-overall['rmse'];allowed=True # app.improves also enforces MAE/NASA
        return dict(score=score,allowed=bool(allowed),by_group=by,values=metric_values(key,m,ds))
    return select

def run_trial(root,out,key,parent_path,ds,plan,name,seed):
    folder=out/key/name
    p=copy.deepcopy(plan);p['training_seed']=seed
    for branch in ('source_spectral_mix','source_compensation','source_quantile_trees'):
        if branch in p:p[branch]['seed']=seed
    # Fixed endpoint comparisons remain intact. New search branches can opt into ramp-aware early stop.
    identity=dict(plan=p,parent_sha256=sha(parent_path))
    if (folder/'result.json').exists():
        r=read(folder/'result.json');assert r['identity']==identity;return r
    folder.mkdir(parents=True,exist_ok=True);save(folder/'planned.json',identity)
    parent=app.backend(key).load(parent_path);initial=metric_values(key,parent,ds)
    initial_meta=copy.deepcopy(parent.meta);choose=selector_for(key,parent,ds)
    start=time.monotonic()
    bootstrap=name.startswith('bootstrap-')
    result=app.execute(key,copy.deepcopy(parent),ds['train'],ds['validation'],p,folder,1800.,
                       selector=None if bootstrap else choose,
                       observer=(lambda m,v:metric_values(key,m,ds)) if bootstrap else None)
    selected=folder/'checkpoint.npz' if result['best_epoch'] else parent_path
    model=app.backend(key).load(selected)
    probes=ds['validation']['x'][:7]
    batch=model.predict(probes);singles=np.asarray([model.predict(x[None])[0] for x in probes])
    np.testing.assert_allclose(batch,singles,rtol=1e-10,atol=1e-9)
    np.testing.assert_allclose(batch[::-1],model.predict(probes[::-1]),rtol=1e-10,atol=1e-9)
    assert sha(parent_path)==identity['parent_sha256']
    result.update(identity=identity,name=name,seed=seed,initial=initial,after=metric_values(key,model,ds),initial_epochs=initial_meta['epochs'],
                  parent_path=str(parent_path),selected_checkpoint=str(selected),selected_sha256=sha(selected),
                  selected_view=choose(model,result['selected']),wall_seconds=time.monotonic()-start,
                  reload_and_order_verified=True,hidden_test_verified=False)
    save(folder/'result.json',result)
    print(key,name,'epochs',result['epochs'],'best',result['best_epoch'],result['selected'],flush=True)
    return result

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--workspace',type=Path,required=True);parser.add_argument('--task',choices=list(PACKS),required=True)
    a=parser.parse_args();root=a.workspace.resolve();key=a.task;out=root/'runs/harness/integrated-v27-configured'
    protocol=dict(version=27,upstream='637184b7466552d4dc95fbc86730de4297d22f1e',merged='fab3b9157daac7ffded449622f60dc061e8993b4',
                  bootstrap_rounds={'A':4,'B':6,'C':4},search_trials=3,confirmation_seeds=[43,44],screen_seed=42,
                  planner='FLAML 2.8.0 CFO categorical mechanism search; forced upstream structural stages are explicitly labelled',
                  model_calls=0,platform_submission=False,hidden_access=False,
                  selection='A pooled nonregression plus worst/mean batch F1 and Batch2 guard; B pooled MAE/RMSE and B1_4/B2_4 MAE/RMSE nonregression; C RMSE with MAE/NASA guard',
                  budget='at most 11 measured trials per task, 1800 seconds per trial; frozen route screen has at most 3 candidates',
                  bootstrap_policy='checked-in v26 primary/secondary metric guards; extra group guards apply to search only; no incumbent registry promotion',
                  holdout='UCI Batch10 excluded from selection; previously disclosed development, never claimed independent',
                  train_metric_semantics='A train excludes exact gas_pair retrieval references only; other fitted experts are not full LOO refits; adapter/fusion_mix=0 denotes absent legacy convex adapter')
    if (out/'protocol.json').exists():assert read(out/'protocol.json')==protocol
    else:save(out/'protocol.json',protocol)
    parent=root/PACKS[key]/'checkpoint.npz';records=[]
    for n in range(2 if key=='C' else protocol['bootstrap_rounds'][key]):
        model=app.backend(key).load(parent)
        ds,evidence=data(root,key,model,source=key=='A' and bool(model.meta.get('gas_margin_heads')))
        save(out/key/f'data-stage-{n+1}.json',evidence)
        plans=app.plans_for(key,model,ds['train'])
        projection=app.policy.projection(ds['train'],ds['validation']) if hasattr(app.policy,'projection') else evidence
        # The first four B probes are the checked-in recovery curriculum.
        desired=(['capacity64','shape_pair','margin_features','source_gas_pairs'] if key=='A' else
                 ['log_physics','clean_polish','physical_residual','log_physics','quantile_trees','source_spectral_mix'] if key=='B' else
                 ['condition_capacity','source_compensation','clean_polish','late_penalty'])[n]
        if desired not in plans:
            records.append(dict(name=f'bootstrap-{n+1:02d}-{desired}',role='structurally_ineligible_skip',family=desired,best_epoch=0))
            continue
        result=run_trial(root,out,key,parent,ds,plans[desired],f'bootstrap-{n+1:02d}-{desired}',42)
        records.append(dict(name=result['name'],role='upstream_curriculum',family=desired,best_epoch=result['best_epoch']))
        parent=Path(result['selected_checkpoint'])
    if key=='C':
        # Only the two core stages are mandatory; remaining work uses the capped controller.
        import c_capped_search
        from evaluation_cache import frozen_compensation_cache
        with frozen_compensation_cache() as stats:
            folder=c_capped_search.main(['--workspace',str(root)])
            save(folder/'evaluation-cache.json',dict(**stats,scope='exact research-only frozen-head outputs'))
        return
    frozen=parent;model=app.backend(key).load(frozen)
    ds,evidence=data(root,key,model,source=key=='A')
    plans=app.plans_for(key,model,ds['train'])
    # Mechanisms, not just learning-rate variants. Preserve source-only fitting.
    if key=='A' and not model.meta.get('gas_margin_heads'):
        base=plans['margin_features'];plain=dict(learning_rate=.0005,hidden=model.meta['hidden'],input_dropout=.15,
            class_weights=[1.]*6,max_epochs=48,patience=12,pair_preserve_strength=True)
        counts=np.bincount(ds['train']['y'],minlength=6);weights=np.clip(np.sqrt(counts.mean()/counts),.5,2.).tolist()
        plans={'source_margin_ramp_earlystop':dict(base,fixed_endpoint=False,min_selection_epoch=8,max_epochs=48,patience=12),
               'source_class_balance':dict(plain,class_weights=weights),
               'source_gain_invariance':dict(plain,amplitude_jitter=.15)}
    elif key=='A' and 'source_gas_pairs' in plans:
        base=plans['source_gas_pairs'];plans={'pairbank_continue':base,
            'pairbank_guarded_earlystop':dict(base,fixed_endpoint=False,min_selection_epoch=8,max_epochs=24,patience=8),
            'pairbank_backbone_anchor':dict(base,fusion_anchor=12.,fixed_endpoint=False,min_selection_epoch=8,max_epochs=24,patience=8)}
    elif key=='B' and 'spectral_continue' in plans:
        base=plans['spectral_continue'];plans={'spectral_continue':base,
            'bearing_balanced_huber':dict(base,balance_power=.5,huber_delta=1.,learning_rate=.0001,fixed_endpoint=False,max_epochs=32,patience=12),
            'late_life_asymmetric':dict(base,late_over_weight=3.,late_threshold=30.,learning_rate=.0001,fixed_endpoint=False,max_epochs=32,patience=12)}
    elif key=='C':
        plans={k:plans[k] for k in ('source_compensation','late_penalty','clean_polish') if k in plans}
    else:
        desired=('quantile_trees','bearing_pairs','physical_residual') if key=='B' else tuple(plans)
        plans={k:plans[k] for k in desired if k in plans} or plans
    excluded=[name for name,plan in plans.items() if not compatible(model,plan)]
    plans={name:plan for name,plan in plans.items() if name not in excluded}
    save(out/key/'search-space.json',dict(parent_sha256=sha(frozen),plans=plans,data=evidence,compatibility_excluded=excluded))
    from flaml import CFO,tune
    names=list(plans);costs={k:float(plans[k]['max_epochs']) for k in names}
    search=CFO(space={'route':tune.choice(names)},metric='loss',mode='min',seed=42,
               points_to_evaluate=[{'route':k} for k in sorted(names,key=costs.get)],
               low_cost_partial_config={'route':min(names,key=costs.get)},cat_hp_cost={'route':[costs[k] for k in names]},cost_attr='time_total_s')
    candidates=[];seen=set();proposals=[]
    for n in range(min(3,len(names))):
        trial_id=str(n);config=search.suggest(trial_id)
        if config is None or config['route'] in seen:break
        family=config['route'];seen.add(family)
        result=run_trial(root,out,key,frozen,ds,plans[family],f'search-{n+1:02d}-{family}',42)
        feedback=dict(config=config,loss=-result['selected_view']['score'],time_total_s=result['wall_seconds'])
        search.on_trial_complete(trial_id,feedback);proposals.append(dict(trial=trial_id,feedback=feedback))
        candidates.append((result,plans[family]));save(out/key/'cfo-feedback.json',proposals)
    candidates.sort(key=lambda t:t[0]['selected_view']['score'],reverse=True)
    confirmations=[];selected=frozen
    if candidates and candidates[0][0]['best_epoch']:
        best,plan=candidates[0]
        for seed in (43,44):confirmations.append(run_trial(root,out,key,frozen,ds,plan,f'confirm-{seed}-{best["name"]}',seed))
        if all(r['best_epoch']>0 for r in confirmations):selected=Path(best['selected_checkpoint'])
    final_model=app.backend(key).load(selected)
    summary=dict(task=key,profile=key+'-Harness',original_sha256=sha(root/PACKS[key]/'checkpoint.npz'),selected_checkpoint=str(selected),
                 selected_sha256=sha(selected),selected_metrics=app.measure(key,final_model,ds['validation']),
                 selected_view=selector_for(key,model,ds)(final_model,app.measure(key,final_model,ds['validation'])),
                 search_promoted=selected!=frozen,bootstrap=records,search=[r['name'] for r,p in candidates],
                 confirmations=[dict(name=r['name'],metrics=r['selected'],accepted=r['best_epoch']>0) for r in confirmations],
                 actual_model_calls=0,hidden_test_verified=False,source=evidence)
    save(out/key/'summary.json',summary);print('COMPLETE',key,summary['selected_metrics'],'search_promoted',summary['search_promoted'],flush=True)

if __name__=='__main__':main()
