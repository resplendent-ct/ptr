"""Source-trained restoration expert with normalized stage-score selection.

The teacher is the inherited predictor on clean public training inputs. No
validation targets fit the forest. Validation selects only a bounded mixture
strength. Inference uses one numeric query and fixed checkpoint state.
"""
import copy
import math
import time
import hashlib
import json
import numpy as np
from numeric_runtime import array
import source_quantile_trees as trees

NAMES=('score_expert_values',)
REFERENCE_NAMES=tuple('score_reference_'+n for n in ('w1','b1','w2','b2','mean','scale'))


def geometry_count(value,seen):
    """Count numerical geometry once per identical fixed shared structure."""
    if isinstance(value,dict):
        digest=hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()
        if digest in seen:return 0
        seen.add(digest)
        if 'nodes' in value and 'roots' in value:
            return 2*sum(row[1]>=0 for row in value['nodes'])+len(value['roots'])+1
        return sum(geometry_count(v,seen) for k,v in value.items() if k not in ('params','shared_sha256'))
    if isinstance(value,list):return sum(geometry_count(v,seen) for v in value)
    return int(isinstance(value,(int,float,bool)))


def parameter_footprint(model,state):
    count=sum(v.size for v in model.params.values())
    count+=sum(np.asarray(v).size for v in state.get('identity_model',{}).get('params',{}).values())
    count+=sum(np.asarray(v).size for v in state.get('identity_backbone',{}).values())
    count+=sum(np.asarray(v).size for e in state.get('memories',[]) for v in e['model']['params'].values())
    count+=sum('floor' in (e.get('risk_blend') or {}) for e in [state]+state.get('memories',[]))
    return count+geometry_count(dict(model.meta,input_alignment=state),set())


def bound_memories(model,state):
    """Keep whole dependency groups while reserving room for the risk grid."""
    from stage_recovery import bounded_memories
    candidates=state.get('memories',[])
    for limit in range(len(candidates),-1,-1):
        selected=bounded_memories(candidates[:limit])
        proposed=dict(state,memories=selected)
        if parameter_footprint(model,proposed)<=99936:
            if selected:state['memories']=selected
            else:state.pop('memories',None)
            return
    raise ValueError('Score expert and reference exceed total parameter budget')


def initialize_reference(model,initial=None):
    if model.meta.get('source_score_reference'):return
    initial=model if initial is None else initial
    if initial.meta.get('feature_transform') or len(initial.mean)!=34:
        raise ValueError('Score reference must be an inherited plain B checkpoint')
    model.meta['source_score_reference']=dict(version=1,hidden=initial.meta['hidden'],target_mean=initial.meta['target_mean'],target_scale=initial.meta['target_scale'])
    for name in ('w1','b1','w2','b2','mean','scale'):
        value=(getattr(initial,name) if name in ('mean','scale') else initial.params[name]).copy()
        key='score_reference_'+name;model.params[key]=value;model.first[key]=np.zeros_like(value);model.second[key]=np.zeros_like(value)
    model.meta['parameter_count']=sum(v.size for v in model.params.values());model.validate()


def validate_reference(model):
    s=model.meta['source_score_reference'];h=s.get('hidden')
    if set(s)!={'version','hidden','target_mean','target_scale'} or s['version']!=1 or type(h) is not int or not 1<=h<=128:
        raise ValueError('Invalid score reference')
    if not math.isfinite(s['target_mean']) or not math.isfinite(s['target_scale']) or s['target_scale']<=0 or np.any(model.params['score_reference_scale']<=0):
        raise ValueError('Invalid score reference normalization')
    return dict(zip(REFERENCE_NAMES,((34,h),(h,),(h,1),(1,),(34,),(34,))))


def reference(key,model,x):
    if key=='C':
        from source_support_guard import reference as predict_reference
        return predict_reference(model,x,bounded=False)
    s=model.meta['source_score_reference'];p=model.params
    z=np.clip((x-p['score_reference_mean'])/p['score_reference_scale'],-10,10)
    hidden=np.tanh(z@p['score_reference_w1']+p['score_reference_b1'])
    return np.maximum(0,(hidden@p['score_reference_w2']+p['score_reference_b2'])[:,0]*s['target_scale']+s['target_mean'])


def geometry(key,x):
    if key=='C':return None
    z=np.sign(x)*np.log1p(abs(x));mean=z.mean(0);scale=np.maximum(z.std(0),1e-5);u=(z-mean)/scale
    precision=np.linalg.inv(u.T@u/len(u)+.1*np.eye(u.shape[1]));distance=np.sum((u@precision)*u,1)
    return dict(mean=mean.tolist(),scale=scale.tolist(),precision=precision.tolist(),limit=float(np.quantile(distance,.995)),
                physics_threshold=np.maximum(np.max(abs(physical_relations(x)),axis=0)*2,.001).tolist())


def physical_relations(x):
    values=[]
    for i in (0,17):
        crest,impulse,mean_abs,peak,rms,shape=[np.maximum(abs(x[:,i+j]),1e-12) for j in (3,5,8,9,11,12)]
        values.extend([np.log(crest*rms/peak),np.log(impulse*mean_abs/peak),np.log(shape*mean_abs/rms)])
    return np.stack(values,1)


def features(key,model,x,p,state,analysis=None):
    if key=='B':
        z=(np.sign(x)*np.log1p(abs(x))-array(state['mean']))/array(state['scale']);precision=array(state['precision'])
        distance=np.maximum(0,np.sum((z@precision)*z,1));residual=z@precision/np.sqrt(precision.diagonal())
        f=np.c_[np.clip(z,-10,10),np.sign(residual)*np.log1p(abs(residual)),p/1000.,np.log1p(np.maximum(p,0)),np.log1p(distance)]
        if 'physics_threshold' in state:
            violation=np.max(abs(physical_relations(x))/array(state['physics_threshold']),axis=1)
            nonnegative=[j for j in range(34) if j not in (13,30)]
            active=np.maximum(np.clip((violation-1)/9,0,1),np.any(x[:,nonnegative]<0,axis=1))
        else:active=np.clip(distance/state['limit']-1,0,1)
        return f,active
    from source_baseline_recovery import analyze
    from source_robust_native import features as derived
    info=analyze(model,x) if analysis is None else analysis
    return derived(model,x,p,info),info[-1].astype(float)


def residual(model,x,p,analysis=None):
    if model.meta['source_score_expert']['dataset']=='C' and analysis is not None and not np.any(analysis[-1]):return np.zeros_like(p)
    s=model.meta['source_score_expert']
    if s['dataset']=='B' and 'physics_threshold' in s['geometry']:
        geometry=s['geometry'];violation=np.max(abs(physical_relations(x))/array(geometry['physics_threshold']),axis=1)
        nonnegative=[j for j in range(34) if j not in (13,30)]
        if not np.any(violation>1.) and not np.any(x[:,nonnegative]<0):return np.zeros_like(p)
    f,active=features(s['dataset'],model,x,p,s['geometry'],analysis=analysis)
    if not np.any(active):return np.zeros_like(p)
    out=np.zeros_like(p);use=active>0
    out[use]=trees.predict_values(f[use],s['forest'],model.params['score_expert_values'])*active[use]
    return out


def prediction(model,p,delta,amount):
    """Apply the same bounded rule in selection and prediction at any strength."""
    if not amount:return p
    s=model.meta['source_score_expert'];guard=s.get('tail_guard')
    legacy=np.maximum(0,p+amount*delta)
    if not guard:return legacy
    if s['dataset']=='B':
        proposed=p+amount*np.where(delta>0,guard['positive_multiplier']*delta,delta)
        proposed=np.where(delta!=0,np.minimum(proposed,guard['cap']),p)
        # For every y <= 30, min(legacy, max(30, proposed)) cannot have
        # larger squared or absolute error than the SAME legacy prediction.
        bounded=np.minimum(legacy,np.maximum(30.,proposed))
        if guard.get('reference_floor'):
            lowered=p+guard['down_multiplier']*np.minimum(bounded-p,0.)
            return np.where(p<=30.,p,np.minimum(p,np.maximum(30.,lowered)))
        return bounded
    return np.maximum(0,p+amount*np.where(delta<0,guard['negative_multiplier']*delta,delta))


def combine(model,x,p,analysis=None):
    s=model.meta['source_score_expert']
    return prediction(model,p,residual(model,x,p,analysis=analysis),s['amount']) if s['amount'] else p


def initialize(key,model,x,targets=None):
    if model.meta.get('source_score_expert'):return
    if model.meta.get('input_alignment') or key not in ('B','C') or len(x)<512:
        raise ValueError('Score expert requires sufficient unaligned source inputs')
    if key=='B' and not model.meta.get('source_score_reference'):raise ValueError('Initial B reference was not preserved')
    from sklearn.ensemble import HistGradientBoostingRegressor
    from threadpoolctl import threadpool_limits
    state=geometry(key,x);rng=np.random.default_rng(590511);fx=[];fy=[];fw=[]
    mask=np.ones(x.shape[1]);scale=x.std(0);center=x.mean(0)
    if key=='C':mask[:]=0;mask[model.meta['source_support_guard']['condition']['sensor_indices']]=1
    for _ in range(3):
        for kind in ('clean','gain','offset','noise','sparse','student','drop'):
            ix=rng.choice(len(x),min(8000,len(x)),replace=False);raw=x[ix];clean=model.predict(raw);q=raw.copy()
            magnitude=np.exp(rng.uniform(np.log(.0005),np.log(1.),(len(ix),1)))
            if kind=='gain':q*=np.exp(rng.uniform(-1,1,q.shape)*magnitude*mask)
            elif kind in ('offset','sparse'):
                change=rng.uniform(-1,1,q.shape)*magnitude*scale*mask
                if kind=='sparse':change*=rng.random(q.shape)<.2
                q+=change
            elif kind in ('noise','student'):
                noise=rng.normal(size=q.shape) if kind=='noise' else rng.standard_t(3,size=q.shape)/np.sqrt(3)
                q+=noise*magnitude*scale*mask
            elif kind=='drop':
                columns=rng.choice(np.flatnonzero(mask),len(q));q[np.arange(len(q)),columns]=center[columns]
            p=model.predict(q);f,_=features(key,model,q,p,state);fx.append(f)
            fy.append(clean-p if kind!='clean' else np.zeros(len(p)));fw.append(np.full(len(p),8. if kind=='clean' else 1.))
    f=np.concatenate(fx);target=np.concatenate(fy);weights=np.concatenate(fw);count,leaves=(64,7) if key=='B' else (192,31)
    with threadpool_limits(limits=1):
        estimator=HistGradientBoostingRegressor(max_iter=count,max_leaf_nodes=leaves,max_bins=63,l2_regularization=50,
            min_samples_leaf=100,learning_rate=.08,early_stopping=False,random_state=590511).fit(f,target,sample_weight=weights)
    forest,values=trees.export(estimator)
    if not np.allclose(trees.predict_values(f[:2048],forest,values),estimator.predict(f[:2048]),rtol=1e-10,atol=1e-9):
        raise ValueError('Portable score expert mismatch')
    model.meta['source_score_expert']=dict(version=1,dataset=key,seed=590511,fit_rows=len(x),augmentation_rows=len(target),
        forest=forest,geometry=state,amount=0.,trees=count,leaves=leaves,feature_count=f.shape[1],
        target='inherited_clean_prediction',selection='normalized_mean_and_worst_gain_v1')
    if key=='B':
        if targets is None or len(targets)!=len(x) or not np.isfinite(targets).all():raise ValueError('B tail bound requires public training targets')
        model.meta['source_score_expert']['tail_guard']=dict(version=1,positive_multiplier=.65,cap_quantile=.65,cap=max(30.,float(np.quantile(targets,.65))),source_rows=len(targets))
        from source_denoising import initialize as initialize_denoising
        initialize_denoising(model,x)
    # C negative-correction damping was rejected: average proxy points fell
    # while its still-negative worst gain earned no worst-stage points.
    # Preserve v59 C initialization; old experimental guarded states remain readable.
    model.params['score_expert_values']=values;model.first['score_expert_values']=np.zeros_like(values);model.second['score_expert_values']=np.zeros_like(values)
    model.meta['parameter_count']=sum(v.size for v in model.params.values());model.validate()
    # Leave the initial C expert unchanged; global leaf updates failed the
    # wider development checks. New C training is confined to the supported
    # current-source inactive adapter.


def validate(model):
    s=model.meta['source_score_expert'];required={'version','dataset','seed','fit_rows','augmentation_rows','forest','geometry','amount','trees','leaves','feature_count','target','selection'}
    expected_target=('source_restoration_refined_clean_prediction' if s['refinement'].get('version')==2 else 'source_label_refined_clean_prediction') if s.get('refinement') else 'inherited_clean_prediction'
    if set(s)-{'tail_guard','refinement'}!=required or s['version']!=1 or s['dataset'] not in ('B','C') or s['seed']!=590511 or s['target']!=expected_target or s['selection']!='normalized_mean_and_worst_gain_v1':raise ValueError('Invalid score expert state')
    if s.get('refinement'):
        from score_leaf_refinement import validate as validate_refinement
        validate_refinement(s)
    guard=s.get('tail_guard')
    if guard:
        if s['dataset']=='B':
            if set(guard)!=({'version','positive_multiplier','cap_quantile','cap','source_rows'}|({'reference_floor','down_multiplier'} if guard.get('version')==2 else set())) or guard['version'] not in (1,2) or (guard['version']==2 and (guard['reference_floor'] is not True or guard['down_multiplier']!=1.1)) or guard['positive_multiplier']!=.65 or guard['cap_quantile']!=.65 or type(guard['source_rows']) is not int or guard['source_rows']<512 or not math.isfinite(guard['cap']) or guard['cap']<30:raise ValueError('Invalid B tail guard')
        elif guard!={'version':1,'negative_multiplier':.75}:raise ValueError('Invalid C tail guard')
    key=s['dataset'];expected=(64,7,71,34) if key=='B' else (192,31,74,24)
    if (s['trees'],s['leaves'],s['feature_count'],len(model.meta.get('raw_paths',model.meta['paths'])))!=expected:raise ValueError('Invalid score expert shape')
    if any(type(s[k]) is not int or s[k]<=0 for k in ('fit_rows','augmentation_rows')) or not math.isfinite(s['amount']) or not 0<=s['amount']<=1:raise ValueError('Invalid score expert training state')
    if key=='B':
        if not model.meta.get('source_score_reference'):raise ValueError('Missing score baseline')
        g=s['geometry']
        if not isinstance(g,dict) or set(g) not in ({'mean','scale','precision','limit'},{'mean','scale','precision','limit','physics_threshold'}):raise ValueError('Invalid score geometry')
        for k,shape in [('mean',(34,)),('scale',(34,)),('precision',(34,34))]:
            a=np.asarray(g[k]);
            if a.shape!=shape or not np.isfinite(a).all():raise ValueError('Invalid score geometry array')
        if np.any(np.asarray(g['scale'])<=0) or not math.isfinite(g['limit']) or g['limit']<=0 or np.linalg.eigvalsh(np.asarray(g['precision'])).min()<=0:raise ValueError('Invalid score geometry scale')
        if 'physics_threshold' in g:
            threshold=np.asarray(g['physics_threshold'])
            if threshold.shape!=(6,) or not np.isfinite(threshold).all() or np.any(threshold<.001):raise ValueError('Invalid physical consistency threshold')
    elif s['geometry'] is not None or not model.meta.get('source_robust_native'):raise ValueError('Invalid C score geometry')
    forest=s['forest']
    if set(forest)!={'roots','nodes','intercept'} or len(forest['roots'])!=s['trees']:raise ValueError('Invalid score forest')
    checked=dict(forest,version=1,steps=0,ramp_epochs=8,maximum=.5,strength=0.,quantile=.5,fit_rows=s['augmentation_rows'],fit_seed=s['seed'],optimizer='source_histogram_quantile_v1')
    if key=='C':
        from c_fast_validate import validate as forest_validate
    else:forest_validate=trees.validate
    n=forest_validate(checked,s['feature_count'],model.params['score_expert_values'],max_nodes=s['trees']*(2*s['leaves']-1))
    return dict(score_expert_values=(n,))


def perturb(key,x,source,model,seed,magnitude,kind):
    rng=np.random.default_rng(seed);q=x.copy();mask=np.ones(x.shape[1]);scale=source.std(0)
    if key=='C':mask[:]=0;mask[model.meta['source_support_guard']['condition']['sensor_indices']]=1
    if kind=='gain':q*=np.exp(rng.uniform(-1,1,(1,q.shape[1]))*magnitude*mask)
    elif kind in ('noise','student'):
        noise=rng.normal(size=q.shape) if kind=='noise' else rng.standard_t(3,size=q.shape)/np.sqrt(3);q+=noise*magnitude*scale*mask
    elif kind=='drop':
        ids=rng.choice(np.flatnonzero(mask),max(1,int(mask.sum()*magnitude)),replace=False);q[:,ids]=source.mean(0)[ids]
    elif kind in ('offset','sparse'):
        change=rng.uniform(-1,1,(1,q.shape[1]))*magnitude*scale*mask
        if kind=='sparse':change*=rng.random((1,q.shape[1]))<.2
        q+=change
    return q


def metrics(y,p):
    e=p-y;return dict(rmse=float(np.sqrt(np.mean(e*e))),mae=float(np.mean(abs(e))))


def gain_score(values):
    mean=float(np.mean(values));worst=float(min(values))
    return dict(mean_gain=mean,worst_gain=worst,score=5*float(np.clip(mean,0,1))+(5/3)*float(np.clip(worst,0,1)))


def select_amount(key,model,training,validation,host_parent,plan,improves):
    """Score proposals on public validation, with the original clean host gate."""
    state=model.meta['source_score_expert'];state['amount']=0.;source=training['x'];x,y=validation['x'],validation['y']
    clean=model.predict(x);clean_delta=residual(model,x,clean);clean_before=metrics(y,clean)
    rng=np.random.default_rng(590601);ids=rng.choice(len(y),min(2048,len(y)),replace=False);vx=x[ids];vy=y[ids]
    restoration_reference=metrics(vy,clean[ids])['rmse'];cases=[];excluded=[]
    specs=[(0,0.,'clean')]+[(seed,mag,kind) for seed in (590609,590617) for mag in (.03,.3) for kind in ('gain','offset','sparse','noise','student','drop')]
    for seed,mag,kind in specs:
        q=perturb(key,vx,source,model,seed,mag,kind);p=model.predict(q);delta=residual(model,q,p)
        baseline=metrics(vy,reference(key,model,q))['rmse'];gap=baseline-restoration_reference
        if gap<=1e-6:excluded.append([seed,mag,kind]);continue
        cases.append((p,delta,baseline,gap,seed,mag,kind))
    if len(cases)<max(4,.8*len(specs)):return dict(accepted=False,reason='insufficient positive reference gaps',excluded=excluded)
    rows=[]
    for amount in (0.,.25,.5,.75,1.):
        candidate_prediction=prediction(model,clean,clean_delta,amount);value=metrics(y,candidate_prediction)
        original_guard=improves(key,value,host_parent,plan)
        # Mean score may trade individual stress losses, but clean RMSE must
        # remain within half a percent of the already-qualified substep.
        clean_guard=value['rmse']<=clean_before['rmse']*1.005+1e-9
        gains=[(b-metrics(vy,prediction(model,p,d,amount))['rmse'])/gap for p,d,b,gap,*_ in cases]
        rows.append(dict(amount=amount,clean=value,allowed=bool(original_guard and clean_guard),**gain_score(gains)))
    best=rows[0]
    for row in rows[1:]:
        if row['allowed'] and row['score']>best['score']+1e-3:best=row
    state['amount']=best['amount'];model.validate()
    return dict(accepted=best['amount']>0,selected=best,parent=rows[0],alternatives=rows,reference='inherited predictor on restored clean inputs; local proxy only',
        scoring_weights=dict(average=5.,worst=5/3),selection_rows=len(ids),scenarios=len(cases),excluded=excluded,selection_uses_public_validation=True)
