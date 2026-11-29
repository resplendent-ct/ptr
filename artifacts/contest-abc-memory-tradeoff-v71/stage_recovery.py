"""Bounded source-only affine sensor recalibration, with unchanged promotion gates.

Calibration statistics come only from public training projections. A candidate
must also perform real inherited-backbone Adam updates. No inference batch stats,
row identities, stage numbers, or synthetic transform parameters are used.
"""
import copy
import hashlib
import time
import shutil
import numpy as np
from numeric_runtime import array as cached_array
from condition_calibration import apply_entry

# Fixed geometric refinement; retain legacy choices and their tie order.
LEGACY_RISK_HIGH=tuple(dict.fromkeys((240.,500.,750.)+tuple(240.*2**(i/4) for i in range(9))))

RISK_HIGH=tuple(dict.fromkeys(LEGACY_RISK_HIGH+tuple(120.*2**(i/16) for i in range(49))))
RISK_FRACTIONS=(0.,.01,.03,.05,.1,.25,.5)

def risk_configurations():
    legacy=[dict(low=lo,high=hi,fraction=f) for lo in (30.,120.,240.) for hi in (240.,500.,750.) for f in (0.,.03,.05)]
    refined=[dict(low=lo,high=hi,fraction=f) for lo in (30.,120.,240.) for hi in LEGACY_RISK_HIGH if hi not in (240.,500.,750.) for f in (0.,.03,.05)]
    original=legacy+refined
    seen={(c['low'],c['high'],c['fraction']) for c in original}
    extra=[dict(low=lo,high=hi,fraction=f) for lo in (30.,120.,240.)
           for hi in RISK_HIGH for f in RISK_FRACTIONS if (lo,hi,f) not in seen]
    return [None]+original+extra



def reference_model(model,full,cached=True):
    anchor=copy.copy(model);anchor.meta=full['meta'];anchor.params={name:model.params[name] for name in full.get('shared_sha256',{})}
    convert=cached_array if cached else np.asarray
    anchor.params.update({name:convert(value,dtype=float) for name,value in full['params'].items()})
    return anchor


def validate(model):
    state=model.meta.get('input_alignment')
    if state is None:return
    if state.get('inactive_adapter'):
        from inactive_adapter import validate as validate_adapter
        validate_adapter(model)
    d=len(model.meta.get('raw_paths',model.meta['paths']))
    for name in ('gain','offset'):
        a=np.asarray(state.get(name),dtype=float)
        if a.shape!=(d,) or not np.isfinite(a).all():raise ValueError('Invalid input alignment')
    if np.any(np.asarray(state['gain'])<=0) or np.any(abs(np.log(state['gain']))>.700001):raise ValueError('Invalid input alignment scale')
    reference=state.get('reference',{})
    for name in ('mean','scale'):
        a=np.asarray(reference.get(name),dtype=float)
        if a.shape!=(d,) or not np.isfinite(a).all():raise ValueError('Invalid calibration reference')
    if np.any(np.asarray(reference['scale'])<=0):raise ValueError('Invalid calibration reference scale')
    precision=np.asarray(state.get('precision'),dtype=float)
    if precision.shape!=(d,d) or not np.isfinite(precision).all() or not np.allclose(precision,precision.T):raise ValueError('Invalid calibration precision')
    if np.linalg.eigvalsh(precision).min()<=0:raise ValueError('Invalid calibration geometry')
    from condition_calibration import validate as validate_conditional
    if 'conditional' in state:validate_conditional(state,d,model.meta['task'])
    blend=state.get('risk_blend')
    if blend is not None:
        if set(blend)!={'low','high','fraction'} or blend['low'] not in (30.,120.,240.) or blend['high'] not in RISK_HIGH or blend['fraction'] not in RISK_FRACTIONS:raise ValueError('Invalid risk preservation blend')
        if 'identity_model' not in state:raise ValueError('Risk preservation needs reference')
    identity_guard=state.get('identity_short_reference_guard')
    if identity_guard is not None and identity_guard not in risk_configurations()[1:]:raise ValueError('Invalid frozen identity guard')
    short_guard=state.get('short_reference_guard')
    if short_guard is not None:
        if model.meta['task']!='regression' or not model.meta.get('source_score_expert') or model.meta['source_score_expert']['dataset']!='B' or short_guard not in risk_configurations()[1:]:raise ValueError('Invalid short reference guard')
        if 'identity_model' not in state:raise ValueError('Short reference guard needs fixed identity')
    full=state.get('identity_model')
    if full is not None:
        if not isinstance(full,dict) or set(full)-{'meta','params','shared_sha256'} or not {'meta','params'}<=set(full) or 'input_alignment' in full['meta']:raise ValueError('Invalid identity model')
        if full['meta'].get('task')!=model.meta['task'] or full['meta'].get('paths')!=model.meta['paths'] or not set(full['params'])<=set(model.params):raise ValueError('Identity model schema mismatch')
        shared=full.get('shared_sha256',{})
        if not (set(full['params'])|set(shared))<=set(model.params) or set(full['params'])&set(shared):raise ValueError('Incomplete reference parameters')
        for name,digest in shared.items():
            if hashlib.sha256(model.params[name].tobytes()).hexdigest()!=digest:raise ValueError('Shared reference geometry changed')
        shadow=reference_model(model,full,cached=False)
        # The frozen branch has no optimizer. Shape-only placeholders validate
        # its own older architecture without touching the live Adam state.
        shadow.first={k:np.zeros_like(v) for k,v in shadow.params.items()}
        shadow.second={k:np.zeros_like(v) for k,v in shadow.params.items()}
        shadow.validate()
    memories=state.get('memories',[])
    if not isinstance(memories,list) or len(memories)>3:raise ValueError('Invalid calibration memory count')
    if memories and (model.meta['task']!='regression' or full is None):raise ValueError('Calibration memory requires regression reference')
    for entry in memories:
        if not isinstance(entry,dict) or set(entry)-{'gain','offset','risk_blend','risk_anchor','short_reference_guard','model','conditional'} or not {'gain','offset','model'}<=set(entry):raise ValueError('Invalid calibration memory')
        # No nested memories or per-query data enter a frozen branch.
        snapshot=entry['model']
        if not isinstance(snapshot,dict) or set(snapshot)!={'meta','params','shared_sha256'} or 'input_alignment' in snapshot['meta']:raise ValueError('Invalid memory snapshot')
        if not (set(snapshot['params'])|set(snapshot['shared_sha256']))<=set(model.params) or set(snapshot['params'])&set(snapshot['shared_sha256']):raise ValueError('Incomplete memory parameters')
        if snapshot['meta'].get('paths')!=model.meta['paths'] or snapshot['meta'].get('task')!=model.meta['task']:raise ValueError('Memory schema mismatch')
        for name,digest in snapshot['shared_sha256'].items():
            if hashlib.sha256(model.params[name].tobytes()).hexdigest()!=digest:raise ValueError('Shared memory geometry changed')
        shadow=reference_model(model,snapshot,cached=False)
        shadow.first={k:np.zeros_like(v) for k,v in shadow.params.items()};shadow.second={k:np.zeros_like(v) for k,v in shadow.params.items()}
        shadow.validate()
        shadow.meta=dict(shadow.meta,input_alignment={k:state[k] for k in ('reference','precision')})
        shadow.meta['input_alignment'].update({k:v for k,v in entry.items() if k!='model'})
        shadow.meta['input_alignment'].pop('risk_anchor',None)
        shadow.meta['input_alignment']['identity_model']=full
        shadow.first={k:np.zeros_like(v) for k,v in shadow.params.items()};shadow.second={k:np.zeros_like(v) for k,v in shadow.params.items()}
        validate(shadow)
    validate_anchors(state)
    if memories and sum(v.size for v in model.params.values())+sum(np.asarray(v).size for v in full['params'].values())+sum(np.asarray(v).size for e in memories for v in e['model']['params'].values())>100000:raise ValueError('Calibration memories exceed parameter budget')
    reference_weights=state.get('identity_backbone')
    if reference_weights is not None:
        if set(reference_weights)!=set(('w1','b1','w2','b2')):raise ValueError('Invalid identity backbone')
        for name,value in reference_weights.items():
            a=np.asarray(value,dtype=float)
            if a.shape!=model.params[name].shape or not np.isfinite(a).all():raise ValueError('Invalid identity parameter')


def route_indices(model,x):
    """One independent likelihood decision per query; no batch/sequence state."""
    state=model.meta.get('input_alignment')
    if state is None:return np.full(len(x),-1,dtype=int)
    x=np.asarray(x);ref=state['reference'];mean=cached_array(ref['mean']);scale=cached_array(ref['scale']);precision=cached_array(state['precision'])
    raw=(x-mean)/scale;raw_distance=np.sum((raw@precision)*raw,axis=1)
    best=raw_distance*.5;routes=np.full(len(x),-1,dtype=int)
    for index,entry in enumerate([state]+state.get('memories',[])):
        fixed=(apply_entry(x,entry)-mean)/scale
        distance=np.sum((fixed@precision)*fixed,axis=1)
        use=distance<best;routes[use]=index;best=np.where(use,distance,best)
    if model.meta.get('source_denoising',{}).get('version',0)>=2:
        from source_denoising import physical_route
        routes=physical_route(model,x,routes)
    return routes


def features_and_mask(model,x):
    state=model.meta.get('input_alignment')
    if state is None:return x,np.zeros(len(x),dtype=bool)
    x=np.asarray(x);corrected=apply_entry(x,state)
    use=route_indices(model,x)==0
    return np.where(use[:,None],corrected,x),use


def apply(model,x):return features_and_mask(model,x)[0]


def alignment_id(entry):
    import json
    extra=json.dumps(entry['conditional'],sort_keys=True,separators=(',',':')).encode() if 'conditional' in entry else b''
    return hashlib.sha256(np.asarray(entry['gain'],dtype='<f8').tobytes()+np.asarray(entry['offset'],dtype='<f8').tobytes()+extra).hexdigest()


def validate_anchors(state):
    memories=state.get('memories',[]);lookup={alignment_id(e):e for e in memories}
    if len(lookup)!=len(memories):raise ValueError('Duplicate calibration memories')
    for entry in [state]+memories:
        seen=set();current=entry
        while current.get('risk_anchor') is not None:
            name=current['risk_anchor']
            if not isinstance(name,str) or name not in lookup or name in seen or not current.get('risk_blend'):
                raise ValueError('Invalid calibration anchor dependency')
            seen.add(name);current=lookup[name]


def bounded_memories(candidates):
    """Keep complete anchor dependencies; never silently change a frozen branch."""
    lookup={alignment_id(e):e for e in candidates};selected=set()
    for entry in candidates:
        closure={alignment_id(entry)};current=entry;valid=True
        while current.get('risk_anchor') is not None:
            name=current['risk_anchor']
            if name not in lookup or name in closure:valid=False;break
            closure.add(name);current=lookup[name]
        if valid and len(selected|closure)<=3:selected.update(closure)
    return [e for e in candidates if alignment_id(e) in selected]


def entry_prediction(model,state,entry,x,depth=0,*,native=None):
    if depth>3:raise ValueError('Calibration anchor recursion exceeds bound')
    branch=model if entry is state else reference_model(model,entry['model'])
    inputs=apply_entry(x,entry)
    corrected=branch._predict_native(inputs) if native is None else native(branch,inputs)
    if model.meta.get('source_denoising',{}).get('version',0)>=3:
        corrected=np.where((corrected>30.)&(corrected<=240.),30.+.9*(corrected-30.),corrected)
    blend=entry.get('risk_blend')
    if blend is not None:
        need=corrected<=blend['high']
        if np.any(need):
            name=entry.get('risk_anchor')
            if name is None:
                ref=reference_model(model,state['identity_model'])
                old=ref._predict_native(x[need]) if native is None else native(ref,x[need])
            else:
                anchor=next((e for e in state.get('memories',[]) if alignment_id(e)==name),None)
                if anchor is None:raise ValueError('Missing calibration anchor')
                old=entry_prediction(model,state,anchor,x[need],depth+1,native=native)
            corrected[need]=np.where(old<=blend['low'],old+blend['fraction']*(corrected[need]-old),corrected[need])
    guard=entry.get('short_reference_guard')
    if guard is not None:
        anchor=reference_without_expert(model,state)
        old=anchor._predict_native(x) if native is None else native(anchor,x)
        corrected=apply_short_guard(corrected,old,guard)
    return corrected


def low_output(value,active):
    return np.where(active&(value<=30.),np.clip(.8*value+5.,0.,30.),value)


def predict(model,x,*,native=None,apply_output=True,apply_memory=True):
    state=model.meta.get('input_alignment') or {};x=np.asarray(x)
    if not state:return model._predict_native(x) if native is None else native(model,x)
    routes=route_indices(model,x);reference=state.get('identity_backbone');full=state.get('identity_model')
    shape=(len(x),len(model.meta['classes'])) if model.meta['classes'] else (len(x),)
    result=np.empty(shape,dtype=float)
    for index,entry in enumerate([state]+state.get('memories',[])):
        use=routes==index
        if np.any(use):result[use]=entry_prediction(model,state,entry,x[use],native=native)
    inactive=routes<0
    if np.any(inactive):
        anchor=copy.copy(model);anchor.params=dict(model.params)
        if full is not None:anchor=reference_model(model,full)
        elif reference is not None:
            for name,value in reference.items():anchor.params[name]=cached_array(value,dtype=float)
        guard=state.get('identity_short_reference_guard')
        old=None
        if native is None and guard is not None and hasattr(anchor,'_predict_without_score_expert'):
            old=anchor._predict_without_score_expert(x[inactive])
            from source_score_expert import combine as score_combine
            result[inactive]=score_combine(anchor,x[inactive],old) if anchor.meta.get('source_score_expert') else old
        else:
            result[inactive]=anchor._predict_native(x[inactive]) if native is None else native(anchor,x[inactive])
        if guard is not None:
            if old is None:
                ref=reference_without_expert(model,state)
                old=ref._predict_native(x[inactive]) if native is None else native(ref,x[inactive])
            result[inactive]=apply_short_guard(result[inactive],old,guard)
        if state.get('inactive_adapter'):
            from inactive_adapter import combine as adapt_inactive
            result[inactive]=adapt_inactive(model,x[inactive],result[inactive])
        if state.get('inactive_denoiser'):
            from source_denoising import combine as denoise_inactive
            result[inactive]=denoise_inactive(model,x[inactive],result[inactive],raw=old)
    if apply_output and model.meta.get('source_denoising',{}).get('version',0)>=4:
        result=low_output(result,routes>=0)
    if apply_memory and state.get('conditional_memory'):
        from c_calibration_memory import combine as combine_memory
        result=combine_memory(model,x,result)
    return result


def reference_without_expert(model,state):
    ref=reference_model(model,state['identity_model'])
    # Only the scalar strength changes. Share immutable geometry and forest
    # metadata instead of copying thousands of nodes on every single query.
    ref.meta=dict(ref.meta)
    if ref.meta.get('source_score_expert'):ref.meta['source_score_expert']=dict(ref.meta['source_score_expert'],amount=0.)
    return ref


def apply_short_guard(prediction,reference,guard):
    return np.where((reference<=guard['low'])&(prediction<=guard['high']),reference+guard['fraction']*(prediction-reference),prediction)


def remembered_alignment(model,state):
    mutable={'w1','b1','w2','b2','residual_w','energy_poly_coef','rmse_coef'}
    shared={name:hashlib.sha256(value.tobytes()).hexdigest() for name,value in model.params.items() if name not in mutable}
    native_meta=copy.deepcopy(model.meta);native_meta.pop('input_alignment',None)
    snapshot=dict(meta=native_meta,params={name:value.tolist() for name,value in model.params.items() if name not in shared},shared_sha256=copy.deepcopy(shared))
    return {**{k:copy.deepcopy(state[k]) for k in ('gain','offset','risk_blend','risk_anchor','short_reference_guard','conditional') if k in state},'model':snapshot}


def same_alignment(a,b):
    if a.get('conditional')!=b.get('conditional'):return False
    return np.allclose(a['gain'],b['gain'],rtol=0,atol=1e-10) and np.allclose(a['offset'],b['offset'],rtol=0,atol=1e-10)


def offer(key,model,plans,diagnosis,history):
    if key not in ('A','B','C'):return plans
    current=diagnosis['projection_signature']['training']
    state=model.meta.get('input_alignment')
    if state:reference=state['reference']
    else:
        reference=next((r.get('diagnosis',{}).get('projection_signature',{}).get('training') for r in history
                        if r.get('diagnosis',{}).get('projection_signature',{}).get('training')),None)
    if not reference or 'quantiles' not in reference or 'covariance' not in reference:return plans
    if not .88<=current['rows']/max(reference['rows'],1)<=1.12:return plans
    a=np.asarray(reference['target_quantiles']);b=np.asarray(current['target_quantiles'])
    if np.max(abs(a-b))/max(float(a[-1]-a[0]),1.)>.05:return plans
    ma=np.asarray(reference['mean']);sa=np.asarray(reference['scale']);mb=np.asarray(current['mean']);sb=np.asarray(current['scale'])
    # Similar standardized feature shapes are necessary; an arbitrary cohort
    # change is not evidence for a sensor calibration correction.
    qa=(np.asarray(reference['quantiles'])-ma)/sa
    qb=(np.asarray(current['quantiles'])-mb)/sb
    if np.quantile(abs(qa-qb),.95)>.1:return plans
    gain=sa/sb;offset=ma-gain*mb
    if np.max(abs(np.log(gain)))>.7 or np.max(abs(offset)/sa)>1.5:return plans
    if state and any(same_alignment(dict(gain=gain,offset=offset),entry) for entry in state.get('memories',[])):return plans
    old_gain=np.asarray(state['gain']) if state else np.ones_like(gain)
    old_offset=np.asarray(state['offset']) if state else np.zeros_like(offset)
    distance=np.max(abs((gain-old_gain)*mb+offset-old_offset)/sa)
    distance=max(distance,float(np.max(abs(np.log(gain/old_gain)))))
    if distance<=.05:return plans
    # Identity mapping cannot improve an already inactive correction branch.
    if state and np.max(abs(gain-1))<1e-10 and np.max(abs(offset)/sa)<1e-10:return plans
    name='fusion_lr2e-06' if key=='A' else 'risk_continue' if key=='B' else 'clean_polish'
    if name not in plans:return plans
    plan=copy.deepcopy(plans[name])
    if key=='A':plan.update(extend_margin_dictionary=False,hold_inherited_ramps=True,margin_step_size=1e-9)
    plan.update(learning_rate=1e-9,residual_learning_rate=1e-9,max_epochs=2,min_epochs=2,patience=2,fixed_endpoint=False,
                _input_alignment=dict(gain=gain.tolist(),offset=offset.tolist(),reference=reference,
                    precision=np.linalg.inv(np.asarray(reference['covariance'])+.001*np.eye(len(gain))).tolist()))
    return {'sensor_recalibration':plan,**plans}


def _execute_alignment(key,model,training,validation,plan,directory,seconds,*,base,measure,load,write_json,**kwargs):
    before=measure(key,model,validation)
    from continuation_policy import regression_ranges
    ranges=regression_ranges(model.predict(validation['x']),validation['y']) if key=='B' else None
    old=copy.deepcopy(model.meta.get('input_alignment'))
    state=copy.deepcopy(plan.get('_input_alignment',old))
    native=copy.deepcopy(model);native.meta.pop('input_alignment',None)
    from types import SimpleNamespace
    alignment_model=SimpleNamespace(meta={'input_alignment':state})
    aligned=lambda d:dict(d,x=apply(alignment_model,d['x']))
    if key in ('A','B','C'):
        if (old or {}).get('identity_model'):state['identity_model']=copy.deepcopy(old['identity_model'])
        else:
            mutable=set(native.params) if key=='A' else {'w1','b1','w2','b2','residual_w','energy_poly_coef','rmse_coef'} if key=='B' else {'w1','b1','w2','b2'}
            state['identity_model']=dict(meta=copy.deepcopy(native.meta),params={name:value.tolist() for name,value in native.params.items() if name in mutable},
                shared_sha256={name:hashlib.sha256(value.tobytes()).hexdigest() for name,value in native.params.items() if name not in mutable})
    if key=='C' and old and old.get('identity_backbone') and not old.get('identity_model'):
        state['identity_model']['params'].update(copy.deepcopy(old['identity_backbone']))
    state.pop('identity_backbone',None)
    if key=='C' and old and old.get('conditional_memory'):
        state['conditional_memory']=copy.deepcopy(old['conditional_memory'])
    if key=='C' and old and old.get('inactive_adapter'):
        state['inactive_adapter']=copy.deepcopy(old['inactive_adapter'])
    if key=='B' and old and old.get('inactive_denoiser'):
        state['inactive_denoiser']=copy.deepcopy(old['inactive_denoiser'])
    if key=='B' and old and 'identity_short_reference_guard' in old:
        state['identity_short_reference_guard']=copy.deepcopy(old['identity_short_reference_guard'])
    if key in ('B','C') and old and (old.get('identity_model') or old.get('identity_backbone')):
        candidates=[remembered_alignment(model,dict(old,identity_model=state['identity_model']))]+copy.deepcopy(old.get('memories',[]))
        memories=[]
        for entry in candidates:
            if same_alignment(entry,state) or any(same_alignment(entry,x) for x in memories):continue
            memories.append(entry)
        if memories:state['memories']=bounded_memories(memories)
    if key in ('B','C') and native.meta.get('source_score_expert'):
        from source_score_expert import bound_memories
        bound_memories(native,state)
    train=aligned(training);valid=aligned(validation)
    bare={k:v for k,v in plan.items() if k!='_input_alignment'}
    # Initial checkpoint/optimizer are unchanged. The affine map is a learned
    # source preprocessing update, not a zero-effect architecture migration.
    calibration_delta=float(np.max(abs(native.predict(train['x'])-model.predict(training['x']))))
    last_prediction=None
    search_info=None
    from validation_workspace import NativeStore
    validation_store=NativeStore(plan,key) if key in ('B','C') else None
    native_validation=validation_store.predict if validation_store else None
    def routed_measure(candidate):
        nonlocal last_prediction,search_info
        view=copy.copy(candidate);view.meta=dict(candidate.meta,input_alignment=state)
        if key=='B' and plan.get('_input_alignment'):
            from selection_rules import short_life_preserved
            state.pop('short_reference_guard',None)
            state.pop('risk_blend',None)
            state.pop('risk_anchor',None)
            calibrated=predict(view,validation['x'],native=native_validation,apply_output=False)
            postprocess=(lambda p:low_output(p,route_indices(view,validation['x'])>=0)) if candidate.meta.get('source_denoising',{}).get('version',0)>=4 else None
            fallback_current=False
            ref=reference_model(candidate,state['identity_model'])
            uncalibrated=ref._predict_native(validation['x']) if native_validation is None else native_validation(ref,validation['x'])
            mask=features_and_mask(view,validation['x'])[1]
            configurations=risk_configurations()
            anchors=[(None,uncalibrated)]
            prior=next((e for e in state.get('memories',[]) if old and same_alignment(e,old)),None)
            if prior is not None:
                anchors.append((alignment_id(prior),entry_prediction(candidate,state,prior,validation['x'],native=native_validation)))
            from recovery_grid import choose
            best,chosen,chosen_anchor,prediction,feasible=choose(calibrated,anchors,mask,validation['y'],configurations,before,ranges,postprocess=postprocess)
            if chosen is not None:state['risk_blend']=chosen
            if chosen_anchor is not None:state['risk_anchor']=chosen_anchor
            # A frozen no-expert identity guards against recovery-induced short-life
            # drift. Only public validation selects the fixed three-number grid.
            short_guard_info=None
            if candidate.meta.get('source_score_expert') and candidate.meta['source_score_expert'].get('tail_guard'):
                ref0=reference_without_expert(candidate,state)
                p0=ref0._predict_native(validation['x']) if native_validation is None else native_validation(ref0,validation['x'])
                base_prediction=prediction if best is not None else calibrated
                short_ranges=copy.deepcopy(ranges)
                reference_ranges=regression_ranges(p0,validation['y'])
                for item in short_ranges:
                    if item['lower']==0:
                        reference_short=next(r for r in reference_ranges if r['lower']==0)
                        for metric in ('rmse','mae'):item[metric]=min(item[metric],reference_short[metric])
                guard_mask=mask if 'identity_short_reference_guard' in state else route_indices(view,validation['x'])<=0
                guarded,config,_,guard_prediction,n=choose(base_prediction,[(None,p0)],guard_mask,validation['y'],configurations,before,short_ranges,postprocess=postprocess)
                if guarded is not None:
                    if config is not None:state['short_reference_guard']=config
                    if 'identity_short_reference_guard' not in state:state['identity_short_reference_guard']=copy.deepcopy(config)
                    best=guarded;prediction=guard_prediction
                else:
                    # Failing this public short-life floor rejects the update;
                    # it cannot silently fall back to an unsafe candidate.
                    best=None;prediction=None;state.pop('risk_blend',None);state.pop('risk_anchor',None)
                    calibrated=model.predict(validation['x']);fallback_current=True
                short_guard_info=dict(feasible=n,selected=config,reference='frozen_identity_without_score_expert',relative_tolerance=.03)
            last_prediction=prediction if best is not None else calibrated
            if postprocess is not None and not fallback_current:last_prediction=postprocess(last_prediction)
            search_info=dict(candidates=len(configurations)+(len(configurations)-1)*(len(anchors)-1),feasible=feasible,selected=chosen,anchor='previous_calibration' if chosen_anchor else 'original_reference',validation_selects_fixed_grid=True,extra_optimizer_epochs=0,short_reference_guard=short_guard_info)
            return measure(key,SimpleNamespace(meta=candidate.meta,predict=lambda x:last_prediction),validation)
        last_prediction=predict(view,validation['x'],native=native_validation)
        return measure(key,SimpleNamespace(meta=candidate.meta,predict=lambda x:last_prediction),validation)
    result=base(key,native,train,valid,bare,directory,seconds,baseline_override=before,
                ranges_override=ranges,candidate_measure=routed_measure,candidate_prediction=lambda candidate:last_prediction,**kwargs)
    if search_info is not None:result['risk_preservation_search']=search_info
    result['input_calibration']=dict(source_only=True,reference_rows=state['reference']['rows'],
        initial_backbone_and_optimizer_preserved=True,calibration_prediction_delta=calibration_delta,
        affine_update_is_not_zero_effect_migration=bool(calibration_delta>1e-8))
    if result['best_epoch']:
        saved=load(directory/'checkpoint.npz');saved.meta['input_alignment']=state;saved.validate();saved.save(directory/'aligned.npz');(directory/'aligned.npz').replace(directory/'checkpoint.npz')
        actual=measure(key,saved,validation)
        if any(not np.isclose(actual[k],v,rtol=1e-10,atol=1e-10) for k,v in result['selected'].items()):raise ValueError('Calibration reload differs')
    write_json(directory/'training.json',result)
    return result


def partial_alignment(old, target, fraction):
    """Source-derived affine step, bounded independently of validation values."""
    if fraction not in (.5,.25):raise ValueError('Invalid calibration backtrack')
    gain=np.asarray(target['gain']);offset=np.asarray(target['offset'])
    previous_gain=np.asarray(old['gain']) if old else np.ones_like(gain)
    previous_offset=np.asarray(old['offset']) if old else np.zeros_like(offset)
    result=copy.deepcopy(target)
    result['gain']=np.exp((1-fraction)*np.log(previous_gain)+fraction*np.log(gain)).tolist()
    result['offset']=((1-fraction)*previous_offset+fraction*offset).tolist()
    return result


def execute(key,model,training,validation,plan,directory,seconds,*,base,measure,load,write_json,**kwargs):
    started=time.monotonic()
    args=dict(base=base,measure=measure,load=load,write_json=write_json,**kwargs)
    first=_execute_alignment(key,model,training,validation,plan,directory,seconds,**args)
    if key!='B' or not plan.get('_input_alignment') or first['best_epoch']:
        return first
    # Each retry starts from the SAME host parent, retaining all original guards.
    # Never retry failed native training or bypass a successful full calibration.
    attempts=[dict(fraction=1.,result=first)];selected=None;complete=True
    for fraction in (.5,.25):
        left=seconds-(time.monotonic()-started)
        if left<15:complete=False;break
        proposal=copy.deepcopy(plan)
        proposal['_input_alignment']=partial_alignment(model.meta.get('input_alignment'),plan['_input_alignment'],fraction)
        folder=directory/('backtrack-'+str(fraction));folder.mkdir()
        result=_execute_alignment(key,model,training,validation,proposal,folder,left,**args)
        attempts.append(dict(fraction=fraction,result=result))
        if result['best_epoch']:
            selected=(fraction,result,folder);break
    final=copy.deepcopy(selected[1] if selected else first)
    trace=[];offset=0
    for attempt in attempts:
        r=attempt['result']
        trace.extend(dict(row,epoch=row['epoch']+offset,calibration_fraction=attempt['fraction']) for row in r['trace'])
        if selected and attempt['fraction']==selected[0]:final['best_epoch']=offset+r['best_epoch']
        offset+=r['epochs']
    if selected:shutil.copy2(selected[2]/'checkpoint.npz',directory/'checkpoint.npz')
    final.update(epochs=offset,trace=trace,total_seconds=time.monotonic()-started,budget_seconds=seconds,
                 seconds=sum(a['result']['seconds'] for a in attempts),
                 preparation_seconds=sum(a['result']['preparation_seconds'] for a in attempts),
                 search_complete=complete and all(a['result']['search_complete'] for a in attempts),
                 calibration_backtracking=dict(bounded_fractions=[1.,.5,.25],same_parent=True,
                   selected_fraction=selected[0] if selected else None,
                   attempts=[dict(fraction=a['fraction'],epochs=a['result']['epochs'],best_epoch=a['result']['best_epoch'],
                                  selected=a['result']['selected']) for a in attempts]))
    write_json(directory/'training.json',final)
    return final


def active_plans(key,model,plans,validation):
    state=model.meta.get('input_alignment') or {}
    # With a frozen identity branch and zero routed validation queries, native
    # backbone training cannot change a validation prediction. Wait for new
    # evidence, rather than executing provably ineffective continuation.
    if 'sensor_recalibration' not in plans and (state.get('identity_model') or state.get('identity_backbone')):
        if not np.any(features_and_mask(model,validation['x'])[1]):return {}
    return plans
