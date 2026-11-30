"""One true source-only epoch with same-unit difference supervision."""
import argparse
import math
from pathlib import Path
import time
import numpy as np
from .model import Model,PARAMETERS,FEATURE_FORMAT,RESIDUAL_FORMAT
from .residual import fit_state,basis
from .features import fit_conditions,extra_features,distances
from .dataset import load
from .storage import read_json,write_json,digest


def migrate(model,x,plan):
    old_input=len(model.mean);old_hidden=model.meta['hidden'];raw=list(model.meta.get('raw_paths',model.meta['paths']))
    kind=plan['features']
    if kind!='none' and not model.meta.get('feature_transform'):
        state=fit_conditions(x,raw) if kind=='condition_sensors' else None
        if state and plan.get('source_condition_scale'):
            sensor_scale=np.asarray(state['sensor_scale']);floor=np.maximum(x[:,state['sensor_indices']].std(0)*1e-4,1e-7)
            state['sensor_scale']=np.where(sensor_scale<floor[None,:],1.,sensor_scale).tolist()
        extras=extra_features(x,kind,state);scale=extras.std(0);scale[scale<1e-12]=1
        model.mean=np.concatenate([model.mean,np.zeros(extras.shape[1]) if plan.get('source_condition_scale') else extras.mean(0)])
        model.scale=np.concatenate([model.scale,np.ones(extras.shape[1]) if plan.get('source_condition_scale') else scale])
        for g in (model.params,model.first,model.second):g['w1']=np.concatenate([g['w1'],np.zeros((extras.shape[1],old_hidden))])
        newpaths=['signed_log::'+p for p in raw] if kind=='raw_plus_signed_log' else ['condition::'+str(i) for i in range(27)]
        model.meta.update(format=FEATURE_FORMAT,feature_transform=kind,raw_paths=raw,paths=raw+newpaths)
        if state:model.meta['condition_state']=state
    elif kind!='none' and model.meta.get('feature_transform')!=kind:raise ValueError('cannot replace an inherited feature transform')
    width=max(plan['hidden'],old_hidden);add=width-old_hidden
    if add:
        rng=np.random.default_rng(np.random.SeedSequence([model.meta['seed'],model.meta['steps'],16010]))
        # New units see only old features initially; their output weights are zero.
        neww=np.zeros((len(model.mean),add));neww[:old_input]=rng.normal(0,1/math.sqrt(old_input),(old_input,add))
        if plan.get('initialize_all_features'):
            rng=np.random.default_rng(20261115)
            neww=rng.normal(0,1/math.sqrt(len(model.mean)),(len(model.mean),add))
        model.params['w1']=np.concatenate([model.params['w1'],neww],axis=1)
        model.params['b1']=np.concatenate([model.params['b1'],np.zeros(add)])
        model.params['w2']=np.concatenate([model.params['w2'],np.zeros((add,1))])
        for g in (model.first,model.second):
            g['w1']=np.concatenate([g['w1'],np.zeros((len(model.mean),add))],axis=1)
            g['b1']=np.concatenate([g['b1'],np.zeros(add)]);g['w2']=np.concatenate([g['w2'],np.zeros((add,1))])
    model.meta.update(hidden=width,parameter_count=sum(v.size for v in model.params.values()),learning_rate=plan['learning_rate'])
    if plan['residual_order'] and not model.meta.get('residual_state'):
        state=fit_state(model.normalized(x),model.mean,model.scale,plan['residual_order'])
        model.meta.update(residual_state=state,residual_steps=0,backbone_steps=model.meta['steps'],format=RESIDUAL_FORMAT)
        for group in (model.params,model.first,model.second):group['residual_w']=np.zeros((len(state['mean']),1))
        model.meta['parameter_count']=sum(v.size for v in model.params.values())
    elif plan['residual_order'] and model.meta['residual_state']['order']!=plan['residual_order']:raise ValueError('cannot replace inherited residual basis')
    model.meta['augmentation_epoch_origin']=model.meta['epochs']
    model.validate()


def grouped_indices(groups):
    _,inverse,counts=np.unique(groups,return_inverse=True,return_counts=True)
    order=np.argsort(inverse,kind='stable')
    return np.split(order,np.cumsum(counts)[:-1])


def pair_indices(groups,rng):
    partner=np.arange(len(groups))
    for ids in grouped_indices(groups):
        partner[ids]=rng.permutation(ids)
    return partner


def difference_loss_delta(pred,target,partner,weight):
    error=(pred-pred[partner])-(target-target[partner]);delta=2*weight*error/len(pred)
    grad=delta.copy();np.add.at(grad,partner,-delta)
    return weight*float(np.mean(error**2)),grad


def condition_groups(model,data):
    state=model.meta['condition_state'];x=data['x']
    z=(x[:,state['setting_indices']]-np.asarray(state['setting_mean']))/np.asarray(state['setting_scale'])
    labels=distances(z,np.asarray(state['centers'])).argmin(1)
    return np.char.add(np.char.add(data['groups'].astype(str),'|condition='),labels.astype(str))


def local_pairs(groups,y,span,rng):
    partner=np.arange(len(y))
    for ids in grouped_indices(groups):
        ids=ids[np.argsort(y[ids],kind='stable')];v=y[ids]
        lo=np.searchsorted(v,v-span,side='left');hi=np.searchsorted(v,v+span,side='right')
        partner[ids]=ids[lo+(rng.random(len(ids))*(hi-lo)).astype(int)]
    return partner


def epoch_streams(model,plan):
    entropy=[plan.get('training_seed',model.meta['seed']),model.meta['epochs']]
    if plan['augmentation_seed']:entropy.append(plan['augmentation_seed'])
    if not plan['rng_streams']:
        rng=np.random.default_rng(np.random.SeedSequence(entropy));return (rng,)*5
    return tuple(np.random.default_rng(np.random.SeedSequence(entropy+[tag])) for tag in range(5))


def effective_probability(plan,epoch):
    if not plan['mixup_decay_epochs']:return plan['mixup_probability']
    fraction=min(1.,max(0.,(epoch-plan['mixup_hold_epochs'])/plan['mixup_decay_epochs']))
    return plan['mixup_probability']*(1-fraction)


def learning_rate(plan,epoch):
    fraction=min(1.,max(0.,(epoch-1)/max(1,plan['lr_decay_epochs']))) if plan['lr_decay_epochs'] else 0.
    if plan.get('cosine_schedule'):
        return plan['learning_rate']*(plan['lr_end_ratio']+(1-plan['lr_end_ratio'])*.5*(1+math.cos(math.pi*fraction)))
    return plan['learning_rate']*(plan['lr_end_ratio']**fraction)


def condition_weights(model,x,power):
    if not power:return np.ones(len(x))
    state=model.meta['condition_state']
    z=(x[:,state['setting_indices']]-np.asarray(state['setting_mean']))/np.asarray(state['setting_scale'])
    labels=distances(z,np.asarray(state['centers'])).argmin(1)
    _,inverse,counts=np.unique(labels,return_inverse=True,return_counts=True)
    weights=(counts[inverse]/len(x))**(-power)
    weights/=weights.mean();weights=np.clip(weights,.5,2.)
    return weights/weights.mean()


def late_weight(plan,epoch):
    return plan['late_over_weight']*min(1.,epoch/max(1,plan['late_ramp_epochs']))


def source_anchor(params,x,teacher,weight):
    h=np.tanh(x@params['w1']+params['b1']);prediction=(h@params['w2']+params['b2'])[:,0]
    error=prediction-teacher;delta=(2*weight*error/len(x))[:,None]
    hd=(delta@params['w2'].T)*(1-h*h)
    return weight*float(np.mean(error**2)),dict(w1=x.T@hd,b1=hd.sum(0),w2=h.T@delta,b2=delta.sum(0))


def prepare_training(model,data,plan):
    """Fixed transforms for this execution's current source projection only."""
    ready=dict(normalized=model.normalized(data['x']))
    if model.meta.get('source_support_guard'):
        from source_support_guard import outside,prepare_reference
        ready['support_mask']=outside(model,data['x'],pending=True)
        ready['support_reference']=prepare_reference(model,data['x'])
        if model.meta.get('source_robust_native'):
            ready['native_forecast']=ready['support_reference'][3]
    for value in ready.values():
        for item in value if isinstance(value,tuple) else (value,):item.flags.writeable=False
    return ready


def fit_epoch(model,data,plan,teacher_targets=None,*,prepared=None):
    if plan.get('native_mixture_continue'):
        state=model.meta['source_robust_native'];state['maximum']=max(.5,state['maximum']-.0125)
    anchor=plan.get('source_anchor_weight',0.)
    if type(anchor) not in (int,float) or not math.isfinite(anchor) or anchor<0:raise ValueError('Invalid source anchor weight')
    if anchor and (model.meta.get('residual_state') or plan['freeze_backbone']):raise ValueError('Source anchor requires a complete trainable backbone')
    if anchor and (teacher_targets is None or teacher_targets.shape!=data['y'].shape or not np.isfinite(teacher_targets).all()):raise ValueError('Finite source teacher targets required')
    ready={} if prepared is None else prepared
    x=ready['normalized'] if 'normalized' in ready else model.normalized(data['x'])
    y=data['y'];target=(y-model.meta['target_mean'])/model.meta['target_scale']
    support=model.meta.get('source_support_guard')
    support_mask=support_reference=None
    if support:
        if plan['mixup_alpha']:raise ValueError('Support guard requires unmixed observations')
        from source_support_guard import outside,prepare_reference,apply_reference
        support['steps']+=1
        support_mask=ready['support_mask'] if 'support_mask' in ready else outside(model,data['x'])
        raw_reference=ready['support_reference'] if 'support_reference' in ready else prepare_reference(model,data['x'])
        support_reference=(apply_reference(model,raw_reference)-model.meta['target_mean'])/model.meta['target_scale']
    compensation=model.meta.get('source_compensation')
    native_state=model.meta.get('source_robust_native')
    if native_state:
        import source_robust_native
        if plan['mixup_alpha']:raise ValueError('Robust native requires unmixed observations')
        native_forecast=ready['native_forecast'] if 'native_forecast' in ready else raw_reference[3]
        native_strength=source_robust_native.strength(model)
    health=model.meta.get('source_health')
    anonymous=model.meta.get('source_anonymous_health')
    if anonymous:
        import source_anonymous_health
        if plan['mixup_alpha']:raise ValueError('Anonymous health requires unmixed current observations')
        anonymous_residual=source_anonymous_health.training_residual(model,data['x']);anonymous_strength=source_anonymous_health.strength(model)
    if health:
        import source_health_prototypes
        if plan['mixup_alpha']:raise ValueError('Health branch requires unmixed current observations')
        health_residual=source_health_prototypes.training_residual(model,data['x'])
    if compensation:
        import source_compensation
        if plan['mixup_alpha']:raise ValueError('Compensation route does not support mixed targets')
        comp_residual,comp_direct=source_compensation.training_outputs(model,data['x'])
    pair_rng,mix_rng,order_rng,coefficient_rng,noise_rng=epoch_streams(model,plan)
    epoch=model.meta['epochs']-model.meta.get('augmentation_epoch_origin',model.meta['epochs'])+1
    probability=effective_probability(plan,epoch);model.meta['learning_rate']=learning_rate(plan,epoch)
    grouped = any(plan[k] for k in ('pair_weight','mixup_alpha','balance_power'))
    if grouped and (data.get('group_membership_known') is False or data.get('groups') is None):
        raise ValueError('Physical engine membership is unavailable; grouped objectives are not allowed')
    groups=condition_groups(model,data) if grouped else None
    pair_groups=data['groups'] if plan['pair_scope']=='engine' else groups
    replacement=bool(plan.get('sample_pairs_with_replacement')) and bool(plan['pair_weight'])
    vectorized=replacement and plan.get('vectorized_pairs',False)
    if vectorized:
        from stability_training import pair_lookup,draw_pairs
        lookup=pair_lookup(pair_groups)
    pair_members={g:np.flatnonzero(pair_groups==g) for g in np.unique(pair_groups)} if replacement and not vectorized else None
    partner=(local_pairs(pair_groups,y,plan['local_cycles'],pair_rng) if plan['local_cycles'] else pair_indices(pair_groups,pair_rng)) if plan['pair_weight'] and not replacement else np.arange(len(y))
    if plan['pair_weight'] and plan['wide_cycles']:
        wide=local_pairs(pair_groups,y,plan['wide_cycles'],pair_rng);partner=np.where(pair_rng.random(len(y))<plan['wide_probability'],wide,partner)
    mix_partner=(local_pairs(groups,y,plan['mixup_local_cycles'],mix_rng) if plan['mixup_local_cycles'] else pair_indices(groups,mix_rng)) if plan['mixup_alpha'] else None
    weights=np.ones(len(y))
    if plan.get('group_dro'):
        from robust_training import group_weights
        weights*=group_weights(model,data,plan['group_dro'])
    if plan['balance_power']:
        _,inverse,counts=np.unique(data['groups'],return_inverse=True,return_counts=True)
        weights*=counts[inverse].astype(float)**(-plan['balance_power']);weights/=weights.mean()
    weights*=condition_weights(model,data['x'],plan['condition_balance_power']);weights/=weights.mean()
    order=order_rng.permutation(len(y));total=0.;total_objective=0.
    from c_adam import Adam
    fast_adam=Adam(model)
    # Pair targets always refer to the same physical training unit; neither unit ID nor time enters prediction.
    for start in range(0,len(y),model.meta['batch_size']):
        ids=order[start:start+model.meta['batch_size']];pids=partner[ids]
        if vectorized:pids=draw_pairs(lookup,ids,pair_rng)
        elif replacement:pids=np.asarray([pair_rng.choice(pair_members[pair_groups[i]]) for i in ids])
        indices=np.concatenate([ids,pids]) if plan['pair_weight'] else ids
        batch=x[indices];batch_target=target[indices];batch_y=y[indices]
        if mix_partner is not None:
            other=mix_partner[indices];lam=coefficient_rng.beta(plan['mixup_alpha'],plan['mixup_alpha'],len(indices))
            lam=np.where(coefficient_rng.random(len(indices))<probability,lam,1.)
            batch=lam[:,None]*batch+(1-lam[:,None])*x[other]
            batch_target=lam*batch_target+(1-lam)*target[other];batch_y=lam*batch_y+(1-lam)*y[other]
        clean_batch=batch.copy() if model.meta.get('residual_state') else batch
        if plan['noise']:batch+=noise_rng.normal(0,plan['noise'],batch.shape)
        hidden_regularization=bool(plan.get('hidden_regularization'))
        if plan['dropout'] and not hidden_regularization:batch*=(noise_rng.random(batch.shape)>=plan['dropout'])/(1-plan['dropout'])
        pre=batch@model.params['w1']+model.params['b1'];h=np.tanh(pre)
        mask=(noise_rng.random(h.shape)>=plan['dropout'])/(1-plan['dropout']) if plan['dropout'] and hidden_regularization else None
        trained_h=h*mask if mask is not None else h;z=trained_h@model.params['w2']+model.params['b2']
        phi=basis(clean_batch,model.meta['residual_state']) if model.meta.get('residual_state') else None
        if phi is not None:z+=phi@model.params['residual_w']
        z=z[:,0];comp_derivative=None
        if native_state and native_strength:
            native=z*model.meta['target_scale']+model.meta['target_mean']
            comp_derivative=(1.-native_strength)*(native>0)
            native=(1.-native_strength)*np.maximum(0.,native)+native_strength*native_forecast[indices]
            z=(native-model.meta['target_mean'])/model.meta['target_scale']
        if compensation and compensation['strength']:
            native=z*model.meta['target_scale']+model.meta['target_mean']
            native,comp_derivative=source_compensation.mixture(native,comp_residual[indices],comp_direct[indices],compensation['strength'],compensation['cap'])
            z=(native-model.meta['target_mean'])/model.meta['target_scale']
        if health and health['strength']:
            native=z*model.meta['target_scale']+model.meta['target_mean'];positive=np.maximum(0.,native);out=positive+health['strength']*health_residual[indices];derivative=(native>0)&(out>0)
            comp_derivative=derivative if comp_derivative is None else comp_derivative*derivative
            z=(np.maximum(0.,out)-model.meta['target_mean'])/model.meta['target_scale']
        if anonymous and anonymous_strength:
            native=z*model.meta['target_scale']+model.meta['target_mean'];out=np.maximum(0.,native)+anonymous_strength*anonymous_residual[indices];derivative=(native>0)&(out>0)
            comp_derivative=derivative if comp_derivative is None else comp_derivative*derivative
            z=(np.maximum(0.,out)-model.meta['target_mean'])/model.meta['target_scale']
        if support:
            active=~support_mask[indices]
            z=np.where(active,z,support_reference[indices])
            comp_derivative=active if comp_derivative is None else comp_derivative*active
        n=len(ids);error=z[:n]-batch_target[:n]
        total+=float(np.square(error).sum());factor=weights[ids]*(1+late_weight(plan,epoch)*((batch_y[:n]<=plan['late_threshold'])&(error>0)))
        delta=np.zeros(len(z));delta[:n]=2*factor*error/n
        objective=float(np.mean(factor*error**2))
        if plan.get('asymmetric_huber_cycles'):
            from selection_rules import asymmetric_huber
            objective, delta[:n] = asymmetric_huber(error, factor,
                plan['asymmetric_huber_cycles']/model.meta['target_scale'], plan.get('asymmetric_over_weight', 2.))
        if plan['pair_weight']:
            pe=(z[:n]-z[n:])-(batch_target[:n]-batch_target[n:]);pd=2*plan['pair_weight']*pe/n
            delta[:n]+=pd;delta[n:]-=pd;objective+=plan['pair_weight']*float(np.mean(pe**2))
        if comp_derivative is not None:delta*=comp_derivative
        total_objective+=objective*n;delta=delta[:,None]
        hidden_delta=delta@model.params['w2'].T
        if plan['saturation_weight'] and not hidden_regularization:
            total_objective+=plan['saturation_weight']*float(np.mean(h*h))*n
            hidden_delta+=2*plan['saturation_weight']*h/h.size
        hd=(hidden_delta*mask if mask is not None else hidden_delta)*(1-h*h)
        if plan['saturation_weight'] and hidden_regularization:
            excess=np.maximum(abs(pre)-2.,0.);hd+=2*plan['saturation_weight']*excess*np.sign(pre)/pre.size
            total_objective+=plan['saturation_weight']*float(np.mean(excess**2))*n
        gradients={'w1':batch.T@hd,'b1':hd.sum(0),'w2':trained_h.T@delta,'b2':delta.sum(0)}
        for k in ('w1','w2'):gradients[k]+=2*plan['l2']*model.params[k]
        if phi is not None:gradients['residual_w']=phi.T@delta+2*plan['residual_l2']*model.params['residual_w']
        if plan['freeze_backbone']:gradients={'residual_w':gradients['residual_w']}
        if anchor:
            anchor_loss,extra=source_anchor(model.params,x[ids],teacher_targets[ids],anchor)
            total_objective+=anchor_loss*n
            for k,g in extra.items():gradients[k]+=g
        if model.meta.get('l2sp'):
            from stability_training import add_gradient
            total_objective+=add_gradient(model,gradients)*n
        norm=math.sqrt(sum(float((g*g).sum()) for g in gradients.values()));model.meta['steps']+=1
        if phi is not None:
            model.meta['residual_steps']+=1;model.meta['backbone_steps']+=1-plan['freeze_backbone']
        if not math.isfinite(norm):raise ValueError('nonfinite gradient')
        if fast_adam.update(gradients,min(1.,5/max(norm,1e-12)),model.meta['learning_rate'],model.meta.get('backbone_steps',model.meta['steps'])):continue
        for k,g in gradients.items():
            t=model.meta['residual_steps'] if k=='residual_w' else model.meta.get('backbone_steps',model.meta['steps'])
            rate=plan['residual_learning_rate'] if k=='residual_w' else model.meta['learning_rate']
            g=g*min(1.,5/max(norm,1e-12));model.first[k]=.9*model.first[k]+.1*g;model.second[k]=.999*model.second[k]+.001*g*g
            model.params[k]-=rate*(model.first[k]/(1-.9**t))/(np.sqrt(model.second[k]/(1-.999**t))+1e-8)
    if compensation:source_compensation.advance(model)
    if health:source_health_prototypes.advance(model)
    if anonymous:source_anonymous_health.advance(model)
    model.meta['epochs']+=1;model.validate();return total/len(y),total_objective/len(y)


def train(parent,source,output,plan,first):
    output.mkdir(parents=True);model=Model.load(parent);data=load(source)
    before=model.predict(data['x']);initial_epochs=model.meta['epochs'];initial_steps=model.meta['steps']
    if first:migrate(model,data['x'],plan)
    initial_error=float(np.max(np.abs(before-model.predict(data['x']))))
    if initial_error>1e-8:raise ValueError('migration changed initial function')
    if first:model.save(output/'initial_checkpoint.npz')
    start=time.perf_counter();loss,objective=fit_epoch(model,data,plan);model.save(output/'checkpoint.npz')
    write_json(output/'training.json',{'parent_sha256':digest(parent),'checkpoint_sha256':digest(output/'checkpoint.npz'),
               'train_sha256':str(data['source_sha256']),'cache_sha256':digest(source),'training_rows':len(data['y']),
               'initial_epochs':initial_epochs,'initial_steps':initial_steps,'epochs':model.meta['epochs'],'steps':model.meta['steps'],
               'loss_scaled_mse':loss,'objective_excluding_l2':objective,'optimizer_reset':False,'migration_max_error':initial_error,
               'plan':plan,'training_seconds':time.perf_counter()-start})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('parent','source','output','plan'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--first',action='store_true');a=p.parse_args();train(a.parent,a.source,a.output,read_json(a.plan),a.first)
