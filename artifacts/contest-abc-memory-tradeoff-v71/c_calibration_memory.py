"""Two causal affine memories fitted from current source data and compact statistics.

Validation chooses correction strength; historical labels never choose updates.
Routing uses one numeric query and fixed condition geometry. Backbone and Adam
are preserved; search iterations are reported separately from gradient steps.
"""
import copy,time
import numpy as np
from numeric_runtime import array

KEY='conditional_memory'

def state_of(model):return model.meta.get('input_alignment',{}).get(KEY)

def distance(model,x):
    from source_support_guard import analyze
    labels,_,d,_=analyze(model,x)
    return np.maximum(d/array(model.meta['source_support_guard']['bounds'])[labels],0.)

def signature(model,training):
    x=training['x'];std=x.std(0)
    return dict(quantiles=np.quantile(x,(.1,.5,.9),axis=0).tolist(),
        scale=np.maximum(std,1e-6).tolist(),active=(std>np.maximum(std,1e-6)*.01).tolist(),
        target_quantiles=np.quantile(training['y'],(.1,.25,.5,.75,.9)).tolist(),
        source_distance_limit=float(np.quantile(distance(model,x),.999)))

def add_signature(model,training,diagnosis):
    if not model.meta.get('source_support_guard'):return
    diagnosis['projection_signature']=copy.deepcopy(diagnosis['projection_signature'])
    diagnosis['projection_signature']['training'][KEY]=signature(model,training)

def restored(x,entry):return (x-array(entry['offset']))/array(entry['gain'])

def fit(model,training,source):
    a=np.asarray(source['quantiles']);b=np.quantile(training['x'],(.1,.5,.9),axis=0)
    scale=np.asarray(source['scale']);active=np.array(source['active'],bool)
    allowed=np.zeros(len(scale),bool)
    allowed[model.meta['source_support_guard']['condition']['sensor_indices']]=True
    active &= allowed
    gain=np.clip((b[2]-b[0])/np.maximum(a[2]-a[0],scale*.01),.5,2.)
    offset=b[1]-gain*a[1]
    return dict(gain=np.where(active,gain,1.).tolist(),offset=np.where(active,offset,0.).tolist())

def routes(model,x,entries):
    best=distance(model,x);route=np.full(len(x),-1,int)
    for j,e in enumerate(entries):
        d=distance(model,restored(x,e));use=(d<best*e['ratio'])&(d<=e['limit'])
        route[use]=j;best=np.where(use,d,best)
    return route,best

def combine(model,x,p):
    state=state_of(model)
    if not state or not state['entries']:return p
    route,_=routes(model,x,state['entries'])
    if not np.any(route>=0):return p
    from stage_recovery import reference_model
    reference=reference_model(model,model.meta['input_alignment']['identity_model'])
    out=p.copy()
    for j,e in enumerate(state['entries']):
        use=route==j
        if np.any(use):
            target=reference.predict(restored(x[use],e))
            out[use]+=e['alpha']*(target-out[use])
    return np.maximum(out,0.)

def validate(model):
    state=state_of(model)
    if state is None:return
    if set(state)!={'version','source','entries'} or state['version']!=1 or not model.meta.get('source_support_guard') or not model.meta['input_alignment'].get('identity_model'):
        raise ValueError('Invalid conditional memory state')
    s=state['source']
    if set(s)!={'quantiles','scale','active','target_quantiles','source_distance_limit'}:raise ValueError('Invalid memory source signature')
    for name,shape in (('quantiles',(3,24)),('scale',(24,)),('active',(24,)),('target_quantiles',(5,))):
        a=np.asarray(s[name])
        if a.shape!=shape or not np.isfinite(a).all():raise ValueError('Invalid memory source statistics')
    if np.any(np.asarray(s['scale'])<=0) or not np.isfinite(s['source_distance_limit']) or s['source_distance_limit']<0:raise ValueError('Invalid memory source support')
    if not isinstance(state['entries'],list) or not 1<=len(state['entries'])<=2:raise ValueError('Invalid conditional memory count')
    settings=model.meta['source_support_guard']['condition']['setting_indices']
    for e in state['entries']:
        if set(e)!={'gain','offset','ratio','alpha','limit'}:raise ValueError('Invalid conditional memory entry')
        g=np.asarray(e['gain']);o=np.asarray(e['offset'])
        if g.shape!=(24,) or o.shape!=(24,) or not np.isfinite(g).all() or not np.isfinite(o).all() or np.any(g<.5) or np.any(g>2.):raise ValueError('Invalid conditional memory map')
        if np.any(g[settings]!=1) or np.any(o[settings]!=0):raise ValueError('Conditional memory changes settings')
        if e['ratio'] not in (.2,.5,.8) or e['alpha'] not in (.1,.25,.5,.75,1.) or not np.isfinite(e['limit']) or e['limit']<0:raise ValueError('Invalid conditional memory gate')

def offer(model,plans,training,history):
    alignment=model.meta.get('input_alignment',{})
    if not alignment.get('identity_model') or not model.meta.get('source_support_guard'):return plans
    state=state_of(model)
    if state and len(state['entries'])>=2:return plans
    source=state['source'] if state else next((r.get('diagnosis',{}).get('projection_signature',{}).get('training',{}).get(KEY)
        for r in history if r.get('diagnosis',{}).get('projection_signature',{}).get('training',{}).get(KEY)),None)
    if source is None:return plans
    ya=np.asarray(source['target_quantiles']);yb=np.quantile(training['y'],(.1,.25,.5,.75,.9))
    if np.max(abs(ya-yb))/max(float(ya[-1]-ya[0]),1.)>.05:return plans
    entry=fit(model,training,source)
    existing=state['entries'] if state else []
    if any(np.allclose(entry['gain'],e['gain'],rtol=0,atol=1e-10) and np.allclose(entry['offset'],e['offset'],rtol=0,atol=1e-10) for e in existing):return plans
    corrected=distance(model,restored(training['x'],entry));_,base=routes(model,training['x'],existing)
    limit=max(source['source_distance_limit'],float(np.quantile(corrected,.999)))
    if not np.any((corrected<base*.8)&(corrected<=limit)):return plans
    plan=dict(_conditional_memory=True,source=copy.deepcopy(source),entry=dict(entry,limit=limit),
        max_epochs=15,min_epochs=1,patience=15,strategy='current_source_affine_two_memories')
    return {'conditional_memory':plan,**plans}

def execute(model,training,validation,plan,directory,seconds,*,measure,improves,write_json):
    from stage_recovery import reference_model
    from source_score_expert import parameter_footprint
    started=time.monotonic();before=measure('C',model,validation)
    candidate=copy.deepcopy(model);old=copy.deepcopy(state_of(model))
    state=dict(version=1,source=copy.deepcopy(plan['source']),entries=[] if old is None else old['entries'])
    candidate.meta['input_alignment'][KEY]=state
    x=validation['x'];y=validation['y'];parent=model.predict(x)
    # The last chosen entry overrides a previous route, so interpolate from the
    # base predictor, not from an already calibrated prediction.
    from stage_recovery import predict as base_predict
    base=base_predict(model,x,apply_memory=False)
    _,best_distance=routes(model,x,state['entries'])
    entry=copy.deepcopy(plan['entry']);fixed=restored(x,entry);d=distance(model,fixed)
    reference=reference_model(model,model.meta['input_alignment']['identity_model'])
    target=reference.predict(fixed);selected=before;chosen=None;choices=[]
    short=y<=30
    def short_metrics(p):
        e=p[short]-y[short]
        return (float(np.sqrt(np.mean(e*e))),float(np.mean(abs(e)))) if short.any() else (0.,0.)
    old_short=short_metrics(parent)
    for ratio in (.2,.5,.8):
        use=(d<best_distance*ratio)&(d<=entry['limit'])
        for alpha in (.1,.25,.5,.75,1.):
            if time.monotonic()-started>max(0.,seconds-2):break
            p=parent.copy();p[use]=base[use]+alpha*(target[use]-base[use]);p=np.maximum(p,0.)
            value=measure('C',candidate,validation,prediction=p);sm=short_metrics(p)
            allowed=improves('C',value,before,plan) and all(a<=b+1e-9 for a,b in zip(sm,old_short))
            choices.append(dict(ratio=ratio,alpha=alpha,metrics=value,allowed=bool(allowed)))
            if allowed and value['rmse']<selected['rmse']:
                selected=value;chosen=dict(entry,ratio=ratio,alpha=alpha)
    count=parameter_footprint(model,model.meta['input_alignment'])
    if chosen:
        state['entries'].append(chosen);count=parameter_footprint(candidate,candidate.meta['input_alignment'])
        if count>99936:chosen=None;selected=before
    if chosen:
        candidate.validate()
        actual=measure('C',candidate,validation)
        np.testing.assert_allclose(actual['rmse'],selected['rmse'],rtol=1e-10,atol=1e-9)
        candidate.save(directory/'checkpoint.npz')
    elapsed=time.monotonic()-started
    result=dict(parent=before,selected=selected,best_epoch=len(choices) if chosen else 0,epochs=len(choices),
        trace=[dict(epoch=len(choices),validation=selected)],seconds=elapsed,total_seconds=elapsed,
        preparation_seconds=0.,budget_seconds=seconds,search_complete=len(choices)==15,migration_max_delta=0.,optimizer_preserved=True,
        conditional_memory=dict(training_algorithm='current_source_quantile_affine_calibration',inherited_optimizer_steps_added=0,
            actual_search_candidates=len(choices),total_parameters_including_geometry=count,accepted=bool(chosen),
            memory_count=len(state['entries']) if chosen else len(old['entries']) if old else 0,choices=choices))
    write_json(directory/'training.json',result)
    return result
