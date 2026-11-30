"""One true source-only epoch with same-unit difference supervision."""
import argparse
import math
from pathlib import Path
import time
import numpy as np
from .model import Model,PARAMETERS,FEATURE_FORMAT,RBF_FORMAT
from .rbf import fit_gates,gates
from .features import fit_conditions,extra_features,physics_schema
from .dataset import load
from .storage import read_json,write_json,digest


def migrate(model,x,plan):
    old_input=len(model.mean);old_hidden=model.meta['hidden'];raw=list(model.meta.get('raw_paths',model.meta['paths']))
    kind=plan['features']
    if kind!='none' and model.meta.get('feature_transform')!=kind:
        if model.meta.get('feature_transform') not in (None,'raw_plus_signed_log'):raise ValueError('incompatible inherited features')
        state=fit_conditions(x,raw) if kind=='condition_sensors' else physics_schema(raw) if kind=='raw_log_physics' else None
        all_extras=extra_features(x,kind,state);extras=all_extras[:,old_input-len(raw):];scale=extras.std(0);scale[scale<1e-12]=1
        model.mean=np.concatenate([model.mean,extras.mean(0)]);model.scale=np.concatenate([model.scale,scale])
        for g in (model.params,model.first,model.second):g['w1']=np.concatenate([g['w1'],np.zeros((extras.shape[1],old_hidden))])
        newpaths=['signed_log::'+p for p in raw]+(['physics::'+str(i) for i in range(24)] if kind=='raw_log_physics' else []) if kind in ('raw_plus_signed_log','raw_log_physics') else ['condition::'+str(i) for i in range(27)]
        model.meta.update(format=FEATURE_FORMAT,feature_transform=kind,raw_paths=raw,paths=raw+newpaths)
        if state:model.meta['physics_state' if kind=='raw_log_physics' else 'condition_state']=state
    elif kind!='none' and model.meta.get('feature_transform')!=kind:raise ValueError('cannot replace an inherited feature transform')
    width=max(plan['hidden'],old_hidden);add=width-old_hidden
    if add:
        rng=np.random.default_rng(np.random.SeedSequence([model.meta['seed'],model.meta['steps'],16010+plan['migration_seed']]))
        # New units see only old features initially; their output weights are zero.
        neww=np.zeros((len(model.mean),add));neww[:old_input]=rng.normal(0,1/math.sqrt(old_input),(old_input,add))
        if plan.get('initialize_all_features'):
            neww=rng.normal(0,1/math.sqrt(len(model.mean)),(len(model.mean),add))
        model.params['w1']=np.concatenate([model.params['w1'],neww],axis=1)
        model.params['b1']=np.concatenate([model.params['b1'],np.zeros(add)])
        model.params['w2']=np.concatenate([model.params['w2'],np.zeros((add,1))])
        for g in (model.first,model.second):
            g['w1']=np.concatenate([g['w1'],np.zeros((len(model.mean),add))],axis=1)
            g['b1']=np.concatenate([g['b1'],np.zeros(add)]);g['w2']=np.concatenate([g['w2'],np.zeros((add,1))])
        if model.meta.get('auxiliary_stage'):
            for g in (model.params,model.first,model.second):g['aux_w']=np.concatenate([g['aux_w'],np.zeros((add,2))])
    if plan.get('aux_weight',0)>0 and not model.meta.get('auxiliary_stage'):
        rng=np.random.default_rng(np.random.SeedSequence([model.meta['seed'],model.meta['steps'],19001]))
        model.params.update(aux_w=rng.normal(0,.05,(width,2)),aux_b=np.zeros(2))
        for g in (model.first,model.second):g.update(aux_w=np.zeros((width,2)),aux_b=np.zeros(2))
        model.meta.update(auxiliary_stage='source_fraction_loglife_v1',auxiliary_steps=0)
    model.meta.update(hidden=width,parameter_count=sum(v.size for v in model.params.values()),learning_rate=plan['learning_rate'])
    if plan['rbf_centers'] and not model.meta.get('rbf_state'):
        model.meta.update(rbf_state=fit_gates(model.normalized(x),plan['rbf_centers']),rbf_steps=0,backbone_steps=model.meta['steps'],format=RBF_FORMAT)
        for group in (model.params,model.first,model.second):group['rbf_w']=np.zeros((plan['rbf_centers'],1))
        model.meta['parameter_count']=sum(v.size for v in model.params.values())
    model.meta['augmentation_epoch_origin']=model.meta['epochs']
    model.validate()


def pair_indices(groups,rng):
    partner=np.arange(len(groups))
    for group in np.unique(groups):
        ids=np.flatnonzero(groups==group);partner[ids]=rng.permutation(ids)
    return partner


def local_pair_indices(groups,y,fraction,rng):
    partner=np.arange(len(groups))
    for group in np.unique(groups):
        ids=np.flatnonzero(groups==group);ids=ids[np.argsort(y[ids],kind='stable')]
        width=max(1,int(np.ceil(len(ids)*fraction)))
        positions=np.arange(len(ids));partner[ids]=ids[rng.integers(np.maximum(0,positions-width),np.minimum(len(ids),positions+width+1))]
    return partner


def time_pair_indices(groups,y,minutes,rng):
    partner=np.arange(len(groups))
    for group in np.unique(groups):
        ids=np.flatnonzero(groups==group);ids=ids[np.argsort(y[ids],kind='stable')];values=y[ids]
        lo=np.searchsorted(values,values-minutes,side='left');hi=np.searchsorted(values,values+minutes,side='right')
        partner[ids]=ids[rng.integers(lo,hi)]
    return partner


def phase_groups(groups,y,threshold):
    return np.char.add(groups.astype(str),np.where(y<=threshold,'|tail','|body'))


def tail_anchor_loss_gradients(params,x,target,weight):
    hidden=np.tanh(x@params['w1']+params['b1']);z=(hidden@params['w2']+params['b2'])[:,0]
    error=z-target;delta=(2*weight*error/len(error))[:,None];dh=(delta@params['w2'].T)*(1-hidden*hidden)
    return weight*float(np.mean(error**2)),{'w1':x.T@dh,'b1':dh.sum(0),'w2':hidden.T@delta,'b2':delta.sum(0)}


def consistency_loss_delta(noisy,clean,weight):
    error=noisy-clean;delta=2*weight*error/len(error)
    return weight*float(np.mean(error**2)),delta,-delta


def mixup_probabilities(y,plan,relative_epoch):
    fraction=min(max(relative_epoch,0)/plan['mixup_decay_epochs'],1.) if plan['mixup_decay_epochs'] else 0.
    probability=plan['mixup_probability']+(plan['mixup_end_probability']-plan['mixup_probability'])*fraction
    return probability*np.where(y<=plan['late_threshold'],plan['tail_mixup_scale'],1.)


def training_pairs(groups,y,plan,rng):
    partner=time_pair_indices(groups,y,plan['pair_local_minutes'],rng) if plan['pair_local_minutes'] else local_pair_indices(groups,y,plan['pair_local_fraction'],rng) if plan['pair_local_fraction'] else pair_indices(groups,rng)
    if plan['pair_wide_probability']:
        wide=time_pair_indices(groups,y,plan['pair_wide_minutes'],rng) if plan['pair_wide_minutes'] else local_pair_indices(groups,y,plan['pair_wide_fraction'],rng)
        partner=np.where(rng.random(len(y))<plan['pair_wide_probability'],wide,partner)
    return partner


def difference_loss_delta(pred,target,partner,weight):
    error=(pred-pred[partner])-(target-target[partner]);delta=2*weight*error/len(pred)
    grad=delta.copy();np.add.at(grad,partner,-delta)
    return weight*float(np.mean(error**2)),grad


def auxiliary_targets(y,groups):
    fraction=np.zeros(len(y))
    for group in np.unique(groups):
        ids=np.flatnonzero(groups==group);fraction[ids]=y[ids]/max(float(y[ids].max()),1.)
    return np.column_stack([fraction,np.log1p(np.maximum(y,0))/max(float(np.log1p(np.maximum(y,0)).max()),1.)])


def auxiliary_loss_gradient(hidden,weight,bias,target,coefficient):
    error=hidden@weight+bias-target;delta=2*coefficient*error/error.size
    return coefficient*float(np.mean(error**2)),hidden.T@delta,delta.sum(0),delta@weight.T


def primary_loss_delta(error,factor,huber_delta):
    if not huber_delta:return float(np.mean(factor*error**2)),2*factor*error/len(error)
    a=np.abs(error);loss=np.where(a<=huber_delta,error**2,2*huber_delta*a-huber_delta**2)
    return float(np.mean(factor*loss)),2*factor*np.clip(error,-huber_delta,huber_delta)/len(error)


def group_mean_loss_delta(error,groups,weight):
    loss=0.;delta=np.zeros_like(error);names=np.unique(groups)
    for group in names:
        ids=np.flatnonzero(groups==group);mean=float(error[ids].mean())
        loss+=weight*mean*mean/len(names);delta[ids]=2*weight*mean/(len(names)*len(ids))
    return loss,delta


def project_conflicting(primary,auxiliary):
    # Project only the auxiliary direction. First-order primary descent is preserved.
    dot=sum(float((primary[k]*g).sum()) for k,g in auxiliary.items())
    norm=sum(float((primary[k]**2).sum()) for k in auxiliary)
    correction=min(dot,0.)/max(norm,1e-30)
    return {k:g-correction*primary[k] for k,g in auxiliary.items()}


def prepare_training(model,data,plan):
    """Scope fixed source transforms to ONE execution, never to serving.

    The execute loop does not replace inputs/scalers or fit these fixed heads.
    Energy and refined risk heads remain live because their coefficients change.
    Calling fit_epoch without this private context retains the general path.
    """
    raw=data['x'];x=model.normalized(raw)
    ready={'normalized':x}
    if model.meta.get('source_quantile_trees'):
        from source_quantile_trees import predict_values
        ready['tree_target']=(predict_values(x,model.meta['source_quantile_trees'],model.params['quantile_values'])-model.meta['target_mean'])/model.meta['target_scale']
    if model.meta.get('source_spectral_mix'):
        from source_spectral_mix import heads
        ready['spectral_heads']=heads(model,raw,normalized=x)
    if model.meta.get('source_life_risk') and not plan.get('risk_kernel_refinement'):
        from source_life_risk import heads
        ready['risk_heads']=heads(model,raw)
    if model.meta.get('source_risk_envelope'):
        from source_risk_envelope import probabilities
        ready['envelope_prob']=probabilities(model,raw)
    if model.meta.get('residual_branch'):
        from residual_branch import features
        ready['residual_features']=features(raw,model.meta['residual_branch'])
    for value in ready.values():
        for item in value if isinstance(value,tuple) else (value,):item.flags.writeable=False
    if model.meta.get('source_rmse_kernel'):
        from source_rmse_kernel import prepare
        ready['rmse_kernel']=prepare(model,data['x'])
    return ready


def fit_epoch(model,data,plan,teacher_targets=None,*,prepared=None):
    if plan.get('spectral_cap_continuation'):
        state=model.meta['source_spectral_mix'];state['kernel_cap']=min(120.,state.get('kernel_cap',60.)+7.5)
    ready={} if prepared is None else prepared
    if model.meta.get('source_rmse_kernel') and 'rmse_kernel' not in ready:
        from source_rmse_kernel import prepare
        ready['rmse_kernel']=prepare(model,data['x'])
    x=ready['normalized'] if 'normalized' in ready else model.normalized(data['x'])
    y=data['y'];target=(y-model.meta['target_mean'])/model.meta['target_scale']
    tree_target=None;tree_strength=0.
    if model.meta.get('source_quantile_trees'):
        if any(plan[k] for k in ('pair_weight','mixup_alpha','consistency_weight','aux_weight','freeze_backbone','freeze_encoder','distill_weight','tail_anchor_weight','projected_tail_weight','group_mean_weight')) or model.meta.get('source_polynomial'):
            raise ValueError('Tree mixture requires unpaired joint backbone continuation')
        from source_quantile_trees import advance,predict_values
        if not model.meta.get('source_spectral_mix'):advance(model)
        tree_strength=model.meta['source_quantile_trees']['strength']
        tree_target=ready['tree_target'] if 'tree_target' in ready else (predict_values(x,model.meta['source_quantile_trees'],model.params['quantile_values'])-model.meta['target_mean'])/model.meta['target_scale']
    spectral_heads=None
    if model.meta.get('source_spectral_mix'):
        from source_spectral_mix import heads,advance
        spectral_heads=ready['spectral_heads'] if 'spectral_heads' in ready else heads(model,data['x']);advance(model)
    energy_head=None
    if model.meta.get('source_energy_correction'):
        from source_energy_correction import direct
        energy_head=direct(model,data['x'])
    risk_heads=None
    if model.meta.get('source_life_risk'):
        from source_life_risk import heads,advance
        risk_heads=ready['risk_heads'] if 'risk_heads' in ready else heads(model,data['x'])
        if not plan.get('hold_life_risk',False):advance(model)
    envelope_prob=None
    if model.meta.get('source_risk_envelope'):
        from source_risk_envelope import probabilities,advance
        envelope_prob=ready['envelope_prob'] if 'envelope_prob' in ready else probabilities(model,data['x'])
        if plan.get('source_risk_envelope'):advance(model)
    branch=model.meta.get('residual_branch')
    if branch:
        from residual_branch import features, output_and_derivative
        residual_features=ready['residual_features'] if 'residual_features' in ready else features(data['x'],branch)
        if any(plan[k] for k in ('mixup_alpha','consistency_weight','freeze_backbone','freeze_encoder')):
            raise ValueError('Residual continuation needs joint, unpaired source updates')
    rng=np.random.default_rng(np.random.SeedSequence([plan.get('training_seed',model.meta['seed']),model.meta['epochs']]))
    grouped = any(plan[k] for k in ('pair_weight','mixup_alpha','balance_power','group_mean_weight','aux_weight'))
    if grouped and (data.get('group_membership_known') is False or data.get('groups') is None):
        raise ValueError('Physical bearing membership is unavailable; grouped objectives are not allowed')
    groups=phase_groups(data['groups'],y,plan['late_threshold']) if grouped and plan['phase_isolated'] else data['groups']
    partner=training_pairs(groups,y,plan,rng) if plan['pair_weight'] else np.arange(len(y))
    order=rng.permutation(len(y));total=0.;total_objective=0.
    mix_partner=(local_pair_indices(groups,y,plan['mixup_local_fraction'],rng) if plan['mixup_local_fraction'] else pair_indices(groups,rng)) if plan['mixup_alpha'] else None
    mix_probabilities=mixup_probabilities(y,plan,model.meta['epochs']-model.meta.get('augmentation_epoch_origin',model.meta['epochs']))
    weights=np.ones(len(y))
    if plan.get('group_dro'):
        from robust_training import group_weights
        weights*=group_weights(model,data,plan['group_dro'])
    if plan['balance_power']:
        names,counts=np.unique(data['groups'],return_counts=True);sizes=dict(zip(names,counts))
        weights*=np.asarray([float(sizes[g])**(-plan['balance_power']) for g in data['groups']]);weights/=weights.mean()
    aux_target=auxiliary_targets(y,data['groups']) if model.meta.get('auxiliary_stage') and plan['aux_weight'] else None
    # Pair targets always refer to the same physical training unit; neither unit ID nor time enters prediction.
    for start in range(0,len(y),model.meta['batch_size']):
        ids=order[start:start+model.meta['batch_size']];pids=partner[ids]
        indices=np.concatenate([ids,pids]) if plan['pair_weight'] else ids
        batch=x[indices].copy();batch_target=target[indices].copy();batch_y=y[indices].copy()
        batch_aux=aux_target[indices].copy() if aux_target is not None else None
        if mix_partner is not None:
            other=mix_partner[indices];lam=rng.beta(plan['mixup_alpha'],plan['mixup_alpha'],len(indices))
            lam=np.where(rng.random(len(indices))<mix_probabilities[indices],lam,1.)
            batch=lam[:,None]*batch+(1-lam[:,None])*x[other]
            batch_target=lam*batch_target+(1-lam)*target[other];batch_y=lam*batch_y+(1-lam)*y[other]
            if batch_aux is not None:batch_aux=lam[:,None]*batch_aux+(1-lam[:,None])*aux_target[other]
        clean_batch=batch.copy()
        if plan['noise']:batch+=rng.normal(0,plan['noise'],batch.shape)
        pre=batch@model.params['w1']+model.params['b1'];h=np.tanh(pre)
        mask=(rng.random(h.shape)>=plan['dropout'])/(1-plan['dropout']) if plan['dropout'] else np.ones_like(h)
        trained_h=h*mask;z=(trained_h@model.params['w2']+model.params['b2'])[:,0]
        phi=gates(clean_batch,model.meta['rbf_state']) if model.meta.get('rbf_state') else None
        if phi is not None:z+=(phi@model.params['rbf_w'])[:,0]
        if branch:
            residual, residual_derivative = output_and_derivative(residual_features[indices]@model.params['residual_w'], branch)
            z += residual[:,0]
        n=len(ids);backbone_factor=np.ones(n)
        if tree_target is not None:
            from source_quantile_trees import scaled_mixture
            floor=-model.meta['target_mean']/model.meta['target_scale']
            z,backbone_factor=scaled_mixture(z,tree_target[indices],floor,tree_strength,model.meta['source_quantile_trees'].get('gate'),model.meta['target_scale'])
        if spectral_heads is not None:
            from source_spectral_mix import mixture
            scale=model.meta['target_scale'];mean=model.meta['target_mean'];raw=z*scale+mean
            value,derivative=mixture(raw,spectral_heads[0][indices],spectral_heads[1][indices],model.meta['source_spectral_mix'])
            z=(value-mean)/scale;backbone_factor*=derivative
        if energy_head is not None:
            from source_energy_correction import mixture
            scale=model.meta['target_scale'];mean=model.meta['target_mean']
            value,derivative=mixture(z*scale+mean,energy_head[indices],model.meta['source_energy_correction'])
            z=(value-mean)/scale;backbone_factor*=derivative
        if risk_heads is not None:
            from source_life_risk import mixture
            scale=model.meta['target_scale'];mean=model.meta['target_mean']
            value,derivative=mixture(z*scale+mean,*(h[indices] for h in risk_heads),model.meta['source_life_risk'])
            z=(value-mean)/scale;backbone_factor*=derivative
        if envelope_prob is not None:
            from source_risk_envelope import mixture
            scale=model.meta['target_scale'];mean=model.meta['target_mean']
            value,derivative=mixture(z*scale+mean,envelope_prob[indices],model.meta['source_risk_envelope'])
            z=(value-mean)/scale;backbone_factor*=derivative
        if model.meta.get('source_rmse_kernel'):
            offset=ready['rmse_kernel']['phi'][indices]@model.params['rmse_coef']
            scale=model.meta['target_scale'];mean=model.meta['target_mean'];value=z*scale+mean+offset
            backbone_factor*=value>0;z=(np.maximum(value,0.)-mean)/scale
        error=z[:n]-batch_target[:n]
        total+=float(np.square(error).sum());factor=weights[ids]*(1+plan['late_over_weight']*((batch_y[:n]<=plan['late_threshold'])&(error>0)))
        objective,primary_delta=primary_loss_delta(error,factor,plan['huber_delta'])
        delta=np.zeros(len(z));delta[:n]=primary_delta*backbone_factor
        if plan['group_mean_weight']:
            loss,gd=group_mean_loss_delta(error,data['groups'][ids],plan['group_mean_weight']);objective+=loss;delta[:n]+=gd
        if plan['pair_weight']:
            pe=(z[:n]-z[n:])-(batch_target[:n]-batch_target[n:]);pd=2*plan['pair_weight']*pe/n
            delta[:n]+=pd;delta[n:]-=pd;objective+=plan['pair_weight']*float(np.mean(pe**2))
        objective+=plan['saturation_weight']*float(np.mean(np.maximum(np.abs(pre)-2,0)**2))
        clean_gradients={}
        if plan['consistency_weight']:
            clean_h=np.tanh(clean_batch@model.params['w1']+model.params['b1']);clean_z=(clean_h@model.params['w2']+model.params['b2'])[:,0]
            loss,noisy_delta,clean_delta=consistency_loss_delta(z,clean_z,plan['consistency_weight']);objective+=loss;delta+=noisy_delta
            cd=clean_delta[:,None];chd=(cd@model.params['w2'].T)*(1-clean_h*clean_h)
            clean_gradients={'w1':clean_batch.T@chd,'b1':chd.sum(0),'w2':clean_h.T@cd,'b2':cd.sum(0)}
        delta=delta[:,None];hidden_gradient=delta@model.params['w2'].T;aux_gradients={}
        if aux_target is not None and not plan['freeze_backbone']:
            loss,aw,ab,ah=auxiliary_loss_gradient(trained_h,model.params['aux_w'],model.params['aux_b'],batch_aux,plan['aux_weight'])
            objective+=loss;hidden_gradient+=ah;aux_gradients={'aux_w':aw,'aux_b':ab}
            model.meta['auxiliary_steps']+=1
        if plan['tail_anchor_weight']:
            anchor_ids=ids[y[ids]<=plan['late_threshold']]
            if len(anchor_ids):
                loss,anchor_gradients=tail_anchor_loss_gradients(model.params,x[anchor_ids],target[anchor_ids],plan['tail_anchor_weight'])
                objective+=loss
                for k,g in anchor_gradients.items():clean_gradients[k]=clean_gradients.get(k,0)+g
        if plan['distill_weight']:
            if teacher_targets is None or teacher_targets.shape!=target.shape:raise ValueError('source teacher predictions required')
            loss,teacher_gradients=tail_anchor_loss_gradients(model.params,x[ids],teacher_targets[ids],plan['distill_weight'])
            objective+=loss
            for k,g in teacher_gradients.items():clean_gradients[k]=clean_gradients.get(k,0)+g
        total_objective+=objective*n
        hd=hidden_gradient*mask*(1-h*h)
        hd+=2*plan['saturation_weight']*np.maximum(np.abs(pre)-2,0)*np.sign(pre)/pre.size
        gradients={'w1':batch.T@hd,'b1':hd.sum(0),'w2':trained_h.T@delta,'b2':delta.sum(0)}
        gradients.update(aux_gradients)
        if phi is not None:
            gradients['rbf_w']=phi.T@delta+2*plan['rbf_l2']*model.params['rbf_w'];model.meta['rbf_steps']+=1
            if not plan['freeze_backbone']:model.meta['backbone_steps']+=1
        if branch:
            gradients['residual_w']=residual_features[indices].T@(delta*residual_derivative)+2*plan.get('residual_l2',branch.get('l2',.003))*model.params['residual_w']
            branch['steps']+=1
        if plan['freeze_backbone']:gradients={k:g for k,g in gradients.items() if k=='rbf_w'}
        for k,g in clean_gradients.items():gradients[k]+=g
        for k in ('w1','w2'):
            if k in gradients:gradients[k]+=2*plan['l2']*model.params[k]
        if plan['projected_tail_weight']:
            tail=ids[y[ids]<=plan['late_threshold']]
            if len(tail):
                loss,extra=tail_anchor_loss_gradients(model.params,x[tail],target[tail],plan['projected_tail_weight'])
                total_objective+=loss*n
                for k,g in project_conflicting(gradients,extra).items():gradients[k]+=g
        if plan['freeze_encoder']:
            gradients.pop('w1');gradients.pop('b1')
        if model.meta.get('l2sp'):
            from stability_training import add_gradient
            total_objective+=add_gradient(model,gradients)*n
        norm=math.sqrt(sum(float((g*g).sum()) for g in gradients.values()));model.meta['steps']+=1;t=model.meta['steps']
        if not math.isfinite(norm):raise ValueError('nonfinite gradient')
        for k,g in gradients.items():
            g=g*min(1.,5/max(norm,1e-12));model.first[k]=.9*model.first[k]+.1*g;model.second[k]=.999*model.second[k]+.001*g*g
            age=model.meta['rbf_steps'] if k=='rbf_w' else model.meta['auxiliary_steps'] if k.startswith('aux_') else model.meta.get('backbone_steps',t)
            lr=plan['rbf_learning_rate'] if k=='rbf_w' else model.meta['learning_rate']
            if k=='residual_w':age=branch['steps'];lr=branch['learning_rate']
            model.params[k]-=lr*(model.first[k]/(1-.9**age))/(np.sqrt(model.second[k]/(1-.999**age))+1e-8)
    if model.meta.get('source_polynomial'):
        from source_polynomial import fit_epoch as fit_polynomial
        model.meta['source_polynomial']['last_source_loss'] = fit_polynomial(model, data['x'], y)
    if model.meta.get('source_energy_correction'):
        from source_energy_correction import fit_epoch as fit_energy
        fit_energy(model,data['x'],y)
    if plan.get('risk_kernel_refinement'):
        from risk_kernel_refinement import fit_epoch as refine_risk
        refine_risk(model,data['x'],y,plan['risk_kernel_refinement']['damping'])
    if model.meta.get('source_rmse_kernel') and not plan.get('hold_rmse_kernel'):
        from source_rmse_kernel import fit_epoch as refine_rmse
        refine_rmse(model,data['x'],y,ready['rmse_kernel'])
    model.meta['epochs']+=1;model.validate();return total/len(y),total_objective/len(y)


def train(parent,source,output,plan,first,teacher_path):
    output.mkdir(parents=True);model=Model.load(parent);data=load(source)
    before=model.predict(data['x']);initial_epochs=model.meta['epochs'];initial_steps=model.meta['steps']
    if first:migrate(model,data['x'],plan)
    initial_error=float(np.max(np.abs(before-model.predict(data['x']))))
    if initial_error>1e-8:raise ValueError('migration changed initial function')
    if first:model.save(output/'initial_checkpoint.npz')
    teacher_targets=None
    if plan['distill_weight']:
        teacher=Model.load(teacher_path)
        if teacher.meta['target_mean']!=model.meta['target_mean'] or teacher.meta['target_scale']!=model.meta['target_scale']:raise ValueError('teacher target scale differs')
        teacher_targets=teacher.forward(teacher.normalized(data['x']))[1][:,0]
    start=time.perf_counter();loss,objective=fit_epoch(model,data,plan,teacher_targets);model.save(output/'checkpoint.npz')
    write_json(output/'training.json',{'parent_sha256':digest(parent),'checkpoint_sha256':digest(output/'checkpoint.npz'),
               'train_sha256':str(data['source_sha256']),'cache_sha256':digest(source),'training_rows':len(data['y']),
               'initial_epochs':initial_epochs,'initial_steps':initial_steps,'epochs':model.meta['epochs'],'steps':model.meta['steps'],
               'loss_scaled_mse':loss,'objective_excluding_l2':objective,'optimizer_reset':False,'migration_max_error':initial_error,
               'plan':plan,'teacher_sha256':digest(teacher_path),'training_seconds':time.perf_counter()-start})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('parent','source','output','plan','teacher'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--first',action='store_true');a=p.parse_args();train(a.parent,a.source,a.output,read_json(a.plan),a.first,a.teacher)
