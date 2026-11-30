"""A/B/C workspace-v2 submission. Credentials and model transport stay on the host."""
import copy
from functools import lru_cache
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import shutil
import time
import uuid

import numpy as np
from input_schema import flatten, expected_values
from model_decisions import request_decision
import continuation_policy as policy

TASKS = ['classification', 'regression']
PACKAGES = {'A': 'trial_a', 'B': 'harness_b_router_v17', 'C': 'harness_c_v6'}
EXPECTED_MODEL = 'Qwen/Qwen3.8-27B'


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':')), encoding='utf-8')


def backend(key):
    return importlib.import_module(PACKAGES[key] + '.model').Model


def rows_data(rows, model):
    paths = model.meta.get('raw_paths', model.meta['paths'])
    classes = model.meta['classes']
    x, y, ids, metadata = [], [], [], []
    fast_c=None
    if not classes and len(paths)==24:
        import c_fast_input
        if c_fast_input.supported(paths):fast_c=c_fast_input.read
    for row in rows:
        values=fast_c(row['inputs'],finite=False) if fast_c else None
        if values is None:values = expected_values(row['inputs'],paths)
        if not isinstance(row['id'], str) or not row['id']:
            raise ValueError('Public row feature/identity contract mismatch')
        target = row['answer']
        if classes:
            target = classes.index(target)
        elif type(target) not in (int, float) or not math.isfinite(target) or target < 0:
            raise ValueError('Invalid public regression target')
        x.append(values); y.append(target); ids.append(row['id']); metadata.append(row.get('meta'))
    if not y or len(set(ids)) != len(ids):
        raise ValueError('Empty split or repeated public row IDs')
    # Explicit source metadata may establish membership. Anonymous row IDs,
    # target values and row positions never do. Metadata never enters predict.
    groups = None; source = None
    if not classes and all(isinstance(m, dict) for m in metadata):
        if all(isinstance(m.get('bearing'), str) and m['bearing'].strip() for m in metadata):
            groups = np.asarray([m['bearing'] for m in metadata]); source = 'meta.bearing'
        elif all(isinstance(m.get('source_subset'), str) and m['source_subset'] and
                 type(m.get('unit')) is int and m['unit'] > 0 for m in metadata):
            if fast_c:
                encoded={}
                for m in metadata:
                    pair=(m['source_subset'],m['unit'])
                    if pair not in encoded:encoded[pair]=json.dumps(pair)
                groups=np.asarray([encoded[(m['source_subset'],m['unit'])] for m in metadata])
            else:groups = np.asarray([json.dumps([m['source_subset'], m['unit']]) for m in metadata])
            source = 'meta.source_subset+meta.unit'
    x=np.asarray(x,dtype=np.float64)
    if fast_c and not np.isfinite(x).all():raise ValueError('model inputs must contain finite numeric features only')
    return dict(x=x, y=np.asarray(y, dtype=np.int64 if classes else np.float64),
                ids=ids, groups=groups, group_membership_known=groups is not None,
                group_source=source, group_unavailable_reason=None if groups is not None else 'complete_explicit_physical_membership_not_provided')


def measure(key, model, data, *, prediction=None):
    prediction = model.predict(data['x']) if prediction is None else prediction
    if key == 'A':
        predicted = prediction.argmax(1)
        cm = np.zeros((len(model.meta['classes']),)*2, dtype=np.int64)
        np.add.at(cm, (data['y'], predicted), 1)
        denom = cm.sum(0) + cm.sum(1)
        f1 = np.divide(2*np.diag(cm), denom, out=np.zeros(len(cm)), where=denom > 0)
        return dict(macro_f1=float(f1.mean()), accuracy=float(np.mean(predicted == data['y'])))
    error = prediction - data['y']
    result = dict(rmse=float(np.sqrt(np.mean(error**2))), mae=float(np.mean(abs(error))))
    if key == 'C':
        from selection_rules import nasa_score
        result['nasa_score'] = nasa_score(prediction, data['y'])
    return result


def improves(key, value, parent, plan=None):
    if key == 'A':
        return (value['accuracy'] >= parent['accuracy'] - 1e-12 and value['macro_f1'] >= parent['macro_f1'] - 1e-12
                and (value['accuracy'] > parent['accuracy'] + 1e-12 or value['macro_f1'] > parent['macro_f1'] + 1e-8))
    # B/C use overall RMSE only; other errors remain diagnostic.
    return value['rmse'] < parent['rmse'] - .001


def _plans_for(key, model, training=None):
    if key == 'A':
        if model.meta.get('source_gas_pairs'):
            from gas_source_views import continuation_routes
            return continuation_routes(model)
        plain = dict(learning_rate=.001, hidden=model.meta['hidden'], input_dropout=.15,
                     class_weights=[1.]*len(model.meta['classes']), max_epochs=64, patience=16,
                     pair_preserve_strength=bool(model.meta.get('gas_pair', {}).get('steps', 0)))
        balanced = dict(plain, learning_rate=.0005)
        if 'Acetaldehyde' in model.meta['classes']:
            balanced['class_weights'] = [2. if x == 'Acetaldehyde' else 1. for x in model.meta['classes']]
        result = {'dropout_continuation': plain, 'balanced_continuation': balanced,
                  'clean_polish': dict(plain, input_dropout=0., learning_rate=.0002)}
        if model.meta['hidden'] < 64:
            result['capacity64'] = dict(balanced, hidden=64)
        result['gain_robust'] = dict(balanced, amplitude_jitter=.15)
        if training is not None and 'x' in training and all(name in model.meta['classes'] for name in ('Ethanol', 'Acetaldehyde')):
            from gas_pair import shape
            z = shape(training['x'])
            if model.meta.get('gas_pair') or all(len(np.unique(z[training['y'] == model.meta['classes'].index(name)], axis=0)) >= 2 for name in ('Ethanol', 'Acetaldehyde')):
                result['shape_pair'] = dict(balanced, learning_rate=.0002, input_dropout=0.,
                    gas_pair=dict(ramp_epochs=12, learning_rate=.01))
        if training is not None:
            counts = np.bincount(training['y'], minlength=len(model.meta['classes']))
            # Training labels alone set these weights; validation never fits them.
            weights = np.clip(np.sqrt(max(float(counts.mean()), 1.) / np.maximum(counts, 1)), .5, 2.)
            result['frequency_balance'] = dict(balanced, class_weights=weights.tolist())
        if model.meta.get('gas_pair'):
            result['shape_experts'] = dict(plain, input_dropout=0., learning_rate=.0001,
                gas_experts=dict(alpha=1., ramp_epochs=8))
        # Structural stages keep the new robust representation reachable before
        # a high Batch2-only expert score can block its introduction.
        if model.meta['hidden']<64:
            return {'capacity64':result['capacity64']}
        if not model.meta.get('gas_pair'):
            return {'shape_pair':result['shape_pair']} if 'shape_pair' in result else result
        common_fusion=dict(plain,input_dropout=0.,learning_rate=.0001,max_epochs=64,patience=64,
                           fusion_anchor=1.,fixed_endpoint=True,margin_fit_maximum=2048,
                           margin_kernel_geometry='rkhs',margin_dictionary_maximum=1024,
                           margin_dictionary_new=128,margin_global_strength=.9)
        if not model.meta.get('gas_margin_heads'):
            return {'margin_features':dict(common_fusion,
                gas_experts=dict(alpha=1.,ramp_epochs=8),
                gas_support_guard=dict(cutoff_factor=.8,width=0.,shape_strength=.2,odds_weight=4.,evidence_cap=math.log(3.),ramp_epochs=8),
                gas_margin_heads=dict(weights=[.25,.5,.25],cutoff_factor=.8,width=0.,ramp_epochs=8))}
        routes = {f'fusion_lr{rate}':dict(common_fusion,learning_rate=rate,max_epochs=16,patience=16,fusion_anchor=5.,extend_margin_dictionary=True)
                  for rate in (2e-6,1e-5,2e-5)}
        routes['margin_C50_damped'] = dict(common_fusion,learning_rate=2e-6,max_epochs=12,patience=12,
            fusion_anchor=5.,margin_static_C=50.,margin_step_size=.05,extend_margin_dictionary=True)
        routes['margin_C100_damped'] = dict(common_fusion,learning_rate=2e-6,max_epochs=4,patience=4,
            fusion_anchor=5.,margin_static_C=100.,margin_step_size=.05,extend_margin_dictionary=True)
        conditional_plan=dict(common_fusion,learning_rate=2e-6,max_epochs=8,patience=8,
            fusion_anchor=5.,margin_step_size=.001,extend_margin_dictionary=False,
            gas_conditional_drift=dict(strength=.7,minimum_log_odds=math.log(3.)),gas_ethylene_drift=dict(strength=.7))
        if model.meta.get('gas_conditional_drift') or (training is not None and len(training['y'])>=1500 and all((training['y']==c).sum()>=8 for c in range(6))):
            routes['conditional_drift']=conditional_plan
        if model.meta.get('source_gas_pairs') or (training is not None and len(training['y'])>=2800 and all((training['y']==c).sum()>=24 for c in range(6))):
            routes['source_gas_pairs']=dict(conditional_plan,learning_rate=1e-8,
                source_gas_pairs=dict(enabled=True),training_seed=42)
            # A full-ramp endpoint can miss an earlier feasible correction.
            from a_source_curriculum import routes as source_routes
            return source_routes(model, training, routes['source_gas_pairs'])
        return routes
    module = importlib.import_module(PACKAGES[key] + '.engine')
    common = dict(module.COMMON, hidden=model.meta['hidden'], learning_rate=.0005,
                  features=model.meta.get('feature_transform', 'none'), max_epochs=64,
                  min_epochs=12, patience=16, pair_weight=0., mixup_alpha=0.,
                  mixup_probability=0., balance_power=0.)
    if key == 'B':
        common.update(l2=.003, noise=.03, dropout=.05, late_threshold=30.)
        routes = {'log_physics': dict(common, features='raw_log_physics', learning_rate=.001),
                  'late_penalty': dict(common, late_over_weight=3., learning_rate=.0002),
                  'clean_polish': dict(common, noise=0., dropout=0., learning_rate=.0002)}
    else:
        common.update(features='condition_sensors', l2=.00003, noise=.01, dropout=.01, condition_balance_power=0.,
                      rng_streams=1, augmentation_seed=808, saturation_weight=.0005)
        routes = {'condition_capacity': dict(common, features='condition_sensors', hidden=128, learning_rate=.001),
                  'late_penalty': dict(common, late_over_weight=.3, late_ramp_epochs=12),
                  'clean_polish': dict(common, noise=0., dropout=0., learning_rate=.0001)}
    if key == 'B':
        routes['physical_residual'] = dict(common, features='raw_log_physics', learning_rate=.0002,
            noise=0., dropout=0., late_over_weight=0., huber_delta=1., residual_l2=.003,
            residual_branch=dict(kind='life_physical', count=20, learning_rate=.003, l2=.003, output_cap_minutes=120.))
        if training is not None and training.get('group_membership_known'):
            routes['bearing_pairs'] = dict(common, features='raw_log_physics', hidden=128,
                learning_rate=.001, pair_weight=.2, pair_local_minutes=120., patience=24)
    for name, plan in routes.items():
        plan['strategy'] = name
        module.validate({k:v for k,v in plan.items() if k not in ('residual_branch', 'residual_l2')} if key == 'B' else plan)
        if key == 'B':
            plan.update(residual_learning_rate=.003, residual_l2=.003)
            if name == 'physical_residual' or model.meta.get('residual_branch'):
                plan['short_life_tolerance'] = .03
        elif key == 'C' and name == 'condition_capacity' and (model.meta.get('feature_transform') != 'condition_sensors' or model.meta['hidden'] < 128):
            plan['reference_reproduction'] = False
            if not model.meta.get('feature_transform'):
                plan['source_support_guard'] = True
                plan['source_robust_native'] = True
                plan.update(source_condition_scale=True,initialize_all_features=True,learning_rate=.002,noise=.01,dropout=.01,augmentation_seed=809,max_epochs=23,min_epochs=23,patience=12,source_leaf_refinement=True)
    if key=='B' and model.meta.get('source_quantile_trees'):
        mature=bool(model.meta.get('source_spectral_mix'))
        continuation=dict(routes['clean_polish'],learning_rate=1e-8,max_epochs=8,patience=8,fixed_endpoint=True,
                 residual_learning_rate=1e-8,short_life_tolerance=.03,short_life_mae_tolerance=.03,
                 source_spectral_mix=dict(seed=42),training_seed=42)
        result={'spectral_continue' if mature else 'source_spectral_mix':continuation}
        available=(training is not None and int(np.count_nonzero(training['y']>=500.))>=64)
        if mature and (model.meta.get('source_energy_correction') or available):
            name='energy_continue' if model.meta.get('source_energy_correction') else 'source_energy_correction'
            result[name]=dict(continuation,max_epochs=16,min_epochs=8,patience=8,fixed_endpoint=False,
                              saturation_weight=0.,source_energy_correction=dict(cutoff=500.,alpha=10.))
        risk_available=training is not None and len(training['y'])>=512 and all(
            min(np.count_nonzero(training['y']<t),np.count_nonzero(training['y']>=t))>=40 for t in (160.,750.))
        if model.meta.get('source_energy_correction') and (model.meta.get('source_life_risk') or risk_available):
            result['risk_continue' if model.meta.get('source_life_risk') else 'source_life_risk']=dict(
                continuation,max_epochs=12,min_epochs=8,patience=4,fixed_endpoint=False,
                saturation_weight=0.,source_life_risk=dict(seed=42))
            if model.meta.get('source_life_risk'):
                result['risk_continue'].update(hold_life_risk=True,learning_rate=2e-6,residual_learning_rate=2e-6,
                                               max_epochs=8,min_epochs=4,patience=4)
        return result
    if key=='B' and model.meta.get('residual_branch'):
        routes['quantile_trees']=dict(routes['clean_polish'],learning_rate=2e-6,max_epochs=16,patience=16,residual_learning_rate=2e-6,short_life_tolerance=.03,short_life_mae_tolerance=.03,source_quantile_trees=dict(quantile=.6,strength=.5,seed=42,gate=dict(floor=240.,width=240.)))
    if key=='C' and model.meta.get('feature_transform')=='condition_sensors' and model.meta['hidden']==128 and not model.meta.get('residual_state') and not model.meta.get('source_robust_native'):
        routes['source_compensation']=dict(routes['clean_polish'],learning_rate=1e-9,max_epochs=8,patience=8,fixed_endpoint=True,
            saturation_weight=0.,source_compensation=dict(leaves=63,strength=.1,cap=10.,seed=42))
    return routes


def plans_for(key, model, training=None):
    from recovery_policy import decorate
    plans=_plans_for(key,model,training)
    if (key=='A' and model.meta.get('gas_margin_heads') and model.meta.get('source_gas_pairs') and not model.meta.get('input_alignment') and training is not None
            and len(training['y'])>=512 and all(np.count_nonzero(training['y']==c)>=8 for c in range(6))):
        # After the source-pair curriculum, continue the inherited RKHS heads
        # on current public training data. Never displace prerequisites.
        # New geometric references start at zero; old parameters and Adam state
        # survive migration, and all inherited mixture strengths remain fixed.
        plans['margin_source_recovery']=dict(hidden=model.meta['hidden'],class_weights=[1.]*6,
            input_dropout=0.,learning_rate=2e-6,fusion_anchor=5.,margin_fit_maximum=2048,
            margin_kernel_geometry='rkhs',margin_step_size=.25,hold_inherited_ramps=True,
            pair_preserve_strength=True,extend_margin_dictionary=True,
            margin_dictionary_maximum=1024,margin_dictionary_new=128,
            fixed_endpoint=False,max_epochs=8,min_epochs=8,patience=8,
            min_selection_epoch=1,selection_primary='macro_f1',source_positive_ratio_guard=True,source_distribution=True)
        if not model.meta.get('a_margin_guard'):
            plans['margin_source_recovery'].update(structural_prerequisite=True,
                strategy='establish_frozen_source_reference_before_residual_training')
    if key=='A' and 'margin_features' in plans:
        # Measure and keep feasible intermediate ramps; the old fixed endpoint
        # could reject every useful earlier epoch and block all later routes.
        plans['margin_features'].update(fixed_endpoint=False,min_epochs=8,patience=12)
        plans['pair_clean_recovery']=dict(hidden=model.meta['hidden'],class_weights=[1.]*len(model.meta['classes']),
            input_dropout=0.,learning_rate=.0002,max_epochs=18,min_epochs=6,patience=6,pair_preserve_strength=True)
    if key=='C' and model.meta.get('source_compensation'):
        # Its source heads are already fitted and its ramp complete; this
        # initialization route would merely repeat tiny backbone updates.
        # The genuine clean/late/capacity continuation routes remain available.
        state=model.meta['source_compensation']
        if state['steps']>=state['ramp_epochs']:plans.pop('source_compensation',None)
        for plan in plans.values():
            if not plan.get('fixed_endpoint'):
                plan.update(max_epochs=min(plan['max_epochs'],12),min_epochs=6,patience=6)
    if key=='C' and model.meta.get('source_robust_native'):
        for plan in plans.values():
            if not plan.get('fixed_endpoint'):
                plan.update(max_epochs=min(plan['max_epochs'],12),min_epochs=6,patience=6)
    if key=='B' and model.meta.get('source_life_risk') and not model.meta.get('input_alignment'):
        state=model.meta['source_life_risk']
        if state['steps']>0 and 'risk_continue' in plans:
            plans['risk_kernel_refine']=dict(plans['risk_continue'],learning_rate=1e-8,
                residual_learning_rate=1e-8,max_epochs=8,min_epochs=8,patience=8,
                risk_kernel_refinement=dict(damping=.25),
                strategy='source_residual_refit_after_inherited_risk_correction')
    if key=='B' and model.meta.get('source_life_risk') and not model.meta.get('input_alignment') and 'risk_continue' in plans:
        state=model.meta.get('source_risk_envelope')
        available=training is not None and len(training['y'])>=512 and min(np.count_nonzero(training['y']<1500.),np.count_nonzero(training['y']>=1500.))>=40
        if (state and state['steps']<state['ramp_epochs']) or (state is None and available):
            plans['source_risk_envelope']=dict(plans['risk_continue'],learning_rate=1e-8,residual_learning_rate=1e-8,
                max_epochs=8,min_epochs=8,patience=8,source_risk_envelope=dict(seed=42),
                strategy='source_fitted_confident_upper_envelope_with_zero_effect_migration')
    if key=='C' and (model.meta.get('feature_transform')!='condition_sensors' or model.meta['hidden']<128):
        # Offer the prerequisite first, retaining fallback routes if it fails.
        plans['condition_capacity']['structural_prerequisite']=True
    if key=='A' and model.meta.get('a_margin_guard') and model.meta.get('gas_margin_heads') and not model.meta.get('input_alignment') and training is not None and len(training['y'])>=512 and all(np.count_nonzero(training['y']==c)>=8 for c in range(6)):
        from a_margin_guard import effective_count
        from a_source_residual import SHAPES
        reserved=0 if model.meta.get('a_source_residual') else sum(int(np.prod(v)) for v in SHAPES.values())
        available=100000-effective_count(model)-reserved
        if available>=0:
            for plan in plans.values():
                plan.update(source_residual=True,fixed_endpoint=False,min_selection_epoch=1)
                if plan.get('extend_margin_dictionary'):
                    plan['margin_dictionary_new']=min(plan.get('margin_dictionary_new',64),available//12)
            if not model.meta.get('a_source_residual') and 'margin_source_recovery' in plans:
                plans['source_residual_recovery']=dict(plans['margin_source_recovery'],
                    structural_prerequisite=True,
                    strategy='initialize_zero_effect_residual_then_train_with_inherited_backbone')
    if key=='B' and model.meta.get('source_risk_envelope') and not model.meta.get('input_alignment') and 'risk_continue' in plans:
        plans['source_rmse_kernel']=dict(plans['risk_continue'],learning_rate=1e-8,residual_learning_rate=1e-8,
            max_epochs=8,min_epochs=8,patience=8,source_rmse_kernel=True,rmse_primary=True,
            hold_life_risk=True,structural_prerequisite=not bool(model.meta.get('source_rmse_kernel')),
            strategy='source_fitted_local_residual_with_rmse_selection')
    if (key=='B' and model.meta.get('source_rmse_kernel') and not model.meta.get('input_alignment')
            and model.meta.get('source_spectral_mix',{}).get('kernel_cap',60.)<120. and 'risk_continue' in plans):
        plans['spectral_cap_continuation']=dict(plans['risk_continue'],learning_rate=1e-8,residual_learning_rate=1e-8,
            max_epochs=8,min_epochs=8,patience=8,rmse_primary=True,
            hold_life_risk=True,hold_rmse_kernel=True,spectral_cap_continuation=True,
            short_life_tolerance=.03,short_life_mae_tolerance=.03,
            strategy='bounded_spectral_cap_ramp_with_rmse_selection')
    if (key=='C' and model.meta.get('source_robust_native',{}).get('maximum',0.)>.5
            and not model.meta.get('input_alignment') and 'clean_polish' in plans):
        plans['native_mixture_continue']=dict(plans['clean_polish'],learning_rate=1e-8,
            max_epochs=8,min_epochs=8,patience=8,noise=0.,dropout=0.,saturation_weight=0.,
            native_mixture_continue=True,strategy='reduce_fixed_tree_share_during_inherited_continuation_with_validation_selection')
    if key in ('B','C'):
        for plan in plans.values():
            plan.pop('short_life_tolerance',None)
            plan.pop('short_life_mae_tolerance',None)
            plan['rmse_primary']=True
    return decorate(key,model,plans)


def expand_a(model, width):
    add = max(0, width-model.meta['hidden'])
    if not add:
        return
    rng = np.random.default_rng(np.random.SeedSequence([model.meta['seed'], model.meta['steps'], 20261117]))
    for group in (model.params, model.first, model.second):
        extra = rng.normal(0, 1/math.sqrt(len(model.mean)), (len(model.mean), add)) if group is model.params else np.zeros((len(model.mean), add))
        group['w1'] = np.concatenate([group['w1'], extra], axis=1)
        group['b1'] = np.concatenate([group['b1'], np.zeros(add)])
        group['w2'] = np.concatenate([group['w2'], np.zeros((add, len(model.meta['classes'])))])
    model.meta.update(hidden=width, parameter_count=sum(x.size for x in model.params.values()))
    model.validate()


def epoch_snapshot(model, parent):
    """Observe the inherited backbone, excluding units added by migration."""
    return dict(steps=model.meta['steps'], epochs=model.meta['epochs'],
                params={name:model.params[name][tuple(slice(0,n) for n in parent.params[name].shape)].copy()
                        for name in ('w1', 'b1', 'w2', 'b2')})


def require_epoch_update(model, previous):
    """Fail before metrics, candidate writes, or a successful round receipt."""
    from contest_harness.errors import HarnessError
    steps, epochs = model.meta.get('steps'), model.meta.get('epochs')
    if type(steps) is not int or type(epochs) is not int or steps <= previous['steps'] or epochs != previous['epochs']+1:
        raise HarnessError('TRAINING_NO_UPDATE', 'Training did not advance optimizer steps and exactly one epoch')
    for group in ('params', 'first', 'second'):
        if any(not np.isfinite(value).all() for value in getattr(model, group).values()):
            raise HarnessError('TRAINING_STATE_INVALID', 'Nonfinite parameters or optimizer state after training')
    changed = []
    for name, old in previous['params'].items():
        current = model.params[name][tuple(slice(0,n) for n in old.shape)]
        if current.shape != old.shape:
            raise HarnessError('TRAINING_STATE_INVALID', 'Inherited backbone shape changed during training')
        if not np.array_equal(current, old):
            changed.append(name)
    if not changed:
        raise HarnessError('TRAINING_NO_UPDATE', 'Training did not update any inherited backbone parameter')
    return dict(steps_before=previous['steps'], steps_after=steps,
                epochs_before=previous['epochs'], epochs_after=epochs,
                inherited_parameter_tensors_changed=changed)


def execute(key, model, training, validation, plan, directory, seconds, *, selector=None, observer=None):
    if key=='C' and plan.get('_conditional_memory'):
        from c_calibration_memory import execute as execute_memory
        return execute_memory(model,training,validation,plan,directory,seconds,measure=measure,improves=improves,write_json=write_json)
    if key=='C' and plan.get('_prior_adapter'):
        from c_prior_adapter import execute as execute_prior
        return execute_prior(model,training,validation,plan,directory,seconds,measure=measure,improves=improves,write_json=write_json)
    if key=='C' and plan.get('_noise_adapter'):
        from c_noise_adapter import execute as execute_noise
        return execute_noise(model,training,validation,plan,directory,seconds,measure=measure,improves=improves,write_json=write_json)
    if key=='C' and plan.get('_inactive_adapter'):
        from inactive_adapter import execute as execute_adapter
        return execute_adapter(model,training,validation,plan,directory,seconds,measure=measure,improves=improves,write_json=write_json)
    if key=='B' and plan.get('_source_denoising'):
        from source_denoising import execute as execute_denoising
        return execute_denoising(model,training,validation,plan,directory,seconds,measure=measure,improves=improves,write_json=write_json)
    if model.meta.get('input_alignment') or plan.get('_input_alignment'):
        if selector is not None or observer is not None:
            raise ValueError('Calibration does not accept external selection callbacks')
        import stage_recovery
        return stage_recovery.execute(key,model,training,validation,plan,directory,seconds,
            base=_execute_base,measure=measure,load=backend(key).load,write_json=write_json)
    return _execute_base(key,model,training,validation,plan,directory,seconds,selector=selector,observer=observer)


def _execute_base(key, model, training, validation, plan, directory, seconds, *, selector=None, observer=None, baseline_override=None, ranges_override=None, candidate_measure=None, candidate_prediction=None):
    execution_start = time.monotonic()
    deadline = execution_start + max(0., seconds)
    before = baseline_override if baseline_override is not None else measure(key, model, validation)
    original = copy.deepcopy(model)
    if key=='B' and not model.meta.get('feature_transform') and not model.meta.get('source_score_reference'):
        from source_score_expert import initialize_reference
        initialize_reference(model)
    if key=='A' and plan.get('source_positive_ratio_guard'):
        from a_margin_guard import initialize
        initialize(model,training['x'])
    if key=='A' and plan.get('source_distribution') and model.meta.get('a_margin_guard'):
        from a_source_distribution import initialize
        initialize(model,training['x'],training['y'])
    if key=='A' and plan.get('source_residual'):
        from a_source_residual import initialize
        initialize(model,training['x'],training['y'])
    view_proof = None
    if key == 'A' and plan.get('source_views'):
        from gas_source_views import source_views
        training, view_proof = source_views(training, plan['source_views'], plan.get('training_seed', model.meta['seed']))
    predictions = model.predict(training['x'])
    worker = None
    if key == 'C' and plan.get('source_support_guard') and not model.meta.get('source_support_guard'):
        from source_support_guard import initialize
        initialize(model,training['x'],training['y'])
        from source_baseline_recovery import initialize as initialize_recovery
        initialize_recovery(model,training['x'],training['y'])
        from c_recovery_refinement import initialize as refine_recovery
        refine_recovery(model,training['x'],training['y'])
    if key == 'A':
        expand_a(model, plan['hidden'])
        model.meta['learning_rate'] = plan['learning_rate']
    else:
        worker = importlib.import_module(PACKAGES[key]+'.worker')
        worker.migrate(model, training['x'], plan)
        if key=='C' and plan.get('source_robust_native'):
            from source_robust_native import initialize
            initialize(model,training['x'],training['y'],spec=dict(retain_source=bool(plan.get('source_leaf_refinement'))))
    if key == 'A' and plan.get('gas_pair'):
        from gas_pair import initialize
        initialize(model, training['x'], training['y'], plan['gas_pair'])
    if key == 'B' and plan.get('residual_branch'):
        from residual_branch import initialize
        initialize(model, training['x'], training['y'], plan['residual_branch'])
    if key == 'B' and plan.get('source_quantile_trees') and not model.meta.get('source_quantile_trees'):
        from source_quantile_trees import initialize
        initialize(model,training['x'],training['y'],plan['source_quantile_trees'])
    if key=='B' and plan.get('source_spectral_mix') and not model.meta.get('source_spectral_mix'):
        from source_spectral_mix import initialize
        initialize(model,training['x'],training['y'],plan['source_spectral_mix'])
    if key=='B' and plan.get('source_energy_correction') and not model.meta.get('source_energy_correction'):
        from source_energy_correction import initialize
        initialize(model,training['x'],training['y'],plan['source_energy_correction'])
    if key=='B' and plan.get('source_life_risk') and not model.meta.get('source_life_risk'):
        from source_life_risk import initialize
        initialize(model,training['x'],training['y'],plan['source_life_risk'])
    if key=='B' and plan.get('source_risk_envelope') and not model.meta.get('source_risk_envelope'):
        from source_risk_envelope import initialize
        initialize(model,training['x'],training['y'],plan['source_risk_envelope'])
    if key=='B' and plan.get('source_rmse_kernel') and not model.meta.get('source_rmse_kernel'):
        from source_rmse_kernel import initialize
        initialize(model,training['x'])
    if key=='C' and plan.get('source_compensation') and not model.meta.get('source_compensation'):
        from source_compensation import initialize
        initialize(model,training['x'],training['y'],plan['source_compensation'])
    if key=='C' and plan.get('source_health') and not model.meta.get('source_health'):
        from source_health_prototypes import initialize
        initialize(model,training,plan['source_health'])
    if key=='C' and plan.get('source_anonymous_health') and not model.meta.get('source_anonymous_health'):
        from source_anonymous_health import initialize
        initialize(model,training['x'],training['y'],plan['source_anonymous_health'])
    if key == 'A' and model.meta.get('gas_pair') and plan.get('pair_preserve_strength'):
        model.meta['gas_pair']['preserve_strength'] = True
    if key == 'B' and model.meta.get('residual_branch') and plan.get('residual_learning_rate'):
        model.meta['residual_branch']['learning_rate'] = plan['residual_learning_rate']
    if key == 'B' and model.meta.get('residual_branch'):
        model.meta['residual_branch']['l2'] = plan.get('residual_l2', model.meta['residual_branch'].get('l2', .003))
    if key == 'A':
        if model.meta.get('gas_experts'):
            for expert in model.meta['gas_experts'].values():expert['preserve_strength'] = True
        elif plan.get('gas_experts'):
            from gas_experts import initialize
            initialize(model, training['x'], training['y'], plan['gas_experts'])
    if key=='A' and plan.get('gas_support_guard') and not model.meta.get('gas_support_guard'):
        from gas_support_guard import initialize
        initialize(model,training['x'],training['y'],plan['gas_support_guard'])
    if key=='A' and plan.get('gas_margin_heads') and not model.meta.get('gas_margin_heads'):
        from gas_margin_heads import initialize
        initialize(model,training['x'],training['y'],plan['gas_margin_heads'])
    dictionary_growth = None
    if key=='A' and plan.get('gas_conditional_drift') and not model.meta.get('gas_conditional_drift'):
        from gas_conditional_drift import initialize
        initialize(model,training['x'],training['y'],plan['gas_conditional_drift'])
    if key=='A' and plan.get('gas_ethylene_drift') and not model.meta.get('gas_ethylene_drift'):
        from gas_ethylene_drift import initialize
        initialize(model,training['x'],training['y'],plan['gas_ethylene_drift'])
    if key=='A' and plan.get('source_gas_pairs') and not model.meta.get('source_gas_pairs'):
        from source_gas_pairs import initialize
        initialize(model,training['x'],training['y'],plan['source_gas_pairs'])
    if key == 'A' and plan.get('extend_margin_dictionary') and model.meta.get('gas_margin_heads'):
        from gas_margin_heads import extend_source_dictionary
        dictionary_growth = extend_source_dictionary(model, training['x'],maximum=plan.get('margin_dictionary_maximum',512),max_new=plan.get('margin_dictionary_new',64))
    if key == 'A' and model.meta.get('gas_margin_heads') and plan.get('margin_fit_maximum'):
        model.meta['gas_margin_heads']['fit_maximum']=plan['margin_fit_maximum']
        model.meta['gas_margin_heads']['kernel_geometry']=plan.get('margin_kernel_geometry','legacy')
        model._margin_fit_cache={}
    if key == 'A' and model.meta.get('gas_margin_heads') and plan.get('margin_global_strength'):
        model.meta['gas_margin_heads'].setdefault('global_adaptation',dict(steps=0,strength=0.,maximum=plan['margin_global_strength'],ramp_epochs=8))
    if key == 'A' and plan.get('margin_static_C') and model.meta.get('gas_margin_heads'):
        model.meta['gas_margin_heads']['heads']['static']['C'] = plan['margin_static_C']
        model.meta['gas_margin_heads']['step_size'] = plan.get('margin_step_size', .05)
        model._margin_fit_cache = {}
    elif key=='A' and plan.get('margin_step_size') and model.meta.get('gas_margin_heads'):
        model.meta['gas_margin_heads']['step_size']=plan['margin_step_size']
    fusion_context=None
    if key=='A' and 'fusion_anchor' in plan:
        import fusion_training,gas_pair,gas_support_guard
        fusion_context=dict(experts=fusion_training.expert_evidence(model,training['x'],training['y']),
                            teacher=gas_pair.softmax(original.forward(original.normalized(training['x']))[1]),
                            support=gas_support_guard.source_support(model,training['x']))
    delta = float(np.max(abs(model.predict(training['x'])-predictions)))
    if delta > 1e-8:
        raise ValueError('Migration changed parent function')
    for group in ('params', 'first', 'second'):
        for name, old in getattr(original, group).items():
            current = getattr(model, group)[name]
            if not np.array_equal(current[tuple(slice(0,n) for n in old.shape)], old):
                raise ValueError('Parent parameters or optimizer state were reset')
    prepared_training = worker.prepare_training(model,training,plan) if key in ('B','C') else None
    from validation_workspace import prepare
    prepared_validation=prepare(key,model,validation['x'],plan) if candidate_measure is None else None
    selected = copy.deepcopy(before); best_epoch = 0; trace = []
    selected_view = selector(original, before) if selector else None
    selection_start = int(plan.get('min_selection_epoch', 1))
    if selection_start < 1 or selection_start > plan['max_epochs']:
        raise ValueError('Selection start outside training budget')
    parent_ranges = ranges_override if ranges_override is not None else policy.regression_ranges(original.predict(validation['x']), validation['y']) if key == 'B' else None
    selected_ranges = parent_ranges; range_rejections = 0
    score_key = ('macro_f1' if plan.get('selection_primary')=='macro_f1' else 'accuracy') if key == 'A' else 'rmse'
    monitor = before[score_key]; last_progress = 0; start = time.monotonic(); stopped_early = False
    for epoch in range(1, plan['max_epochs']+1):
        if time.monotonic() >= deadline:
            break
        previous = epoch_snapshot(model, original)
        if key == 'A' and fusion_context is not None:
            loss,_=fusion_training.fit_epoch(model,training['x'],training['y'],fusion_context['experts'],
                training_seed=plan.get('training_seed',model.meta['seed']),teacher=fusion_context['teacher'],anchor=plan['fusion_anchor'],
                guard_support=fusion_context['support'],class_weights=plan['class_weights'],
                hold_ramps=plan.get('hold_inherited_ramps',False),
                advance_ramp_branches=plan.get('advance_ramp_branches',()))
        elif key == 'A':
            loss = model.fit(training['x'], training['y'], 1, class_weights=plan['class_weights'],
                             input_dropout=plan['input_dropout'], amplitude_jitter=plan.get('amplitude_jitter', 0.),sam_rho=plan.get('sam_rho',0.),
                             training_seed=plan.get('training_seed'))[0]
        else:
            loss, _ = worker.fit_epoch(model, training, plan, prepared=prepared_training)
        update = require_epoch_update(model, previous)
        epoch_prediction=None
        if candidate_measure:
            value=candidate_measure(model)
        else:
            epoch_prediction=prepared_validation.predict(model) if prepared_validation else model.predict(validation['x'])
            value=measure(key,model,validation,prediction=epoch_prediction)
        # The secondary guard is anchored to the parent, not to an
        # incidental earlier epoch. Rank all feasible epochs by the primary.
        better = (value[score_key] > selected[score_key] + 1e-8 if key == 'A'
                  else value[score_key] < selected[score_key] - .001)
        if key == 'A' and abs(value[score_key]-selected[score_key]) <= 1e-12:
            secondary='accuracy' if score_key=='macro_f1' else 'macro_f1'
            better = value[secondary] > selected[secondary] + 1e-8
        view = selector(model, value) if selector else None
        if view is not None:
            if not math.isfinite(view['score']) or type(view['allowed']) is not bool:
                raise ValueError('Invalid public validation selector result')
            better = view['score'] > selected_view['score'] + 1e-10
        value_ranges = None
        if key == 'B' and improves(key, value, before, plan):
            value_ranges = policy.regression_ranges(candidate_prediction(model) if candidate_prediction else epoch_prediction if epoch_prediction is not None else model.predict(validation['x']), validation['y'])
            range_rejections += int(not policy.ranges_preserved(value_ranges, parent_ranges))
        range_allowed = True
        parent_gate = improves(key, value, before, plan)
        # A robustness selector may improve perturbed validation while clean
        # hard metrics tie. Both clean metrics must still be nonregressing.
        if key=='A' and view is not None and plan.get('allow_equal_clean_for_robustness'):
            parent_gate = value['accuracy']>=before['accuracy']-1e-12 and value['macro_f1']>=before['macro_f1']-1e-12
        eligible = (parent_gate and range_allowed and
                    (view is None or view['allowed']) and epoch >= selection_start and
                    (not plan.get('fixed_endpoint') or epoch == plan['max_epochs']))
        newly_selected = eligible and (better or (view is None and not best_epoch))
        if newly_selected:
            pending = directory/'pending.npz'
            model.save(pending); pending.replace(directory/'checkpoint.npz')
            selected = value; best_epoch = epoch; selected_ranges = value_ranges
            selected_view = view
        score = view['score'] if view is not None else value[score_key]
        if epoch == 1 and view is not None:
            monitor = selector(original, before)['score']
        progress = ((view['allowed'] and parent_gate and score > monitor+1e-6) if view is not None else
                    (score > monitor+1e-6 if key == 'A' else score < monitor-.001))
        if progress:
            monitor = score; last_progress = epoch
        trace.append(dict(epoch=epoch, metrics=value, loss=float(loss), steps=model.meta['steps'], update=update,
                          range_allowed=range_allowed, life_ranges=value_ranges, selection=view,
                          eligible=bool(eligible), newly_selected=bool(newly_selected),
                          logged_values=observer(model,value) if observer else None))
        if not plan.get('fixed_endpoint') and epoch >= max(plan.get('min_epochs',12), selection_start) and epoch-last_progress >= plan['patience']:
            stopped_early = True
            break
    source_refinement=None
    source_rows=getattr(model,'_c_refinement_rows',None) if key=='C' else None
    if best_epoch and plan.get('source_leaf_refinement') and source_rows is not None and selector is None and candidate_measure is None:
        # Epoch buffers are no longer used; release them before leaf fitting.
        del prepared_training,prepared_validation
        from c_source_refinement import refine
        refined=backend(key).load(directory/'checkpoint.npz')
        prior=dict(selected);proof=refine(refined,source_rows);value=measure(key,refined,validation)
        accepted=value['rmse']<=prior['rmse']+1e-10
        source_refinement=dict(proof,before=prior,after=value,accepted=accepted,source_only=True)
        if accepted:
            pending=directory/'refined.npz';refined.save(pending);pending.replace(directory/'checkpoint.npz');selected=value
    consistency_proof=None
    if key=='C' and best_epoch and plan.get('source_leaf_refinement') and not original.meta.get('c_rmse_consistency') and selector is None and candidate_measure is None:
        from c_rmse_consistency import initialize
        refined=backend(key).load(directory/'checkpoint.npz');prior=dict(selected)
        initialize(refined,training['x']);value=measure(key,refined,validation)
        accepted=value['rmse']<=prior['rmse']+1e-10
        consistency_proof=dict(before=prior,after=value,accepted=accepted,source_only=True)
        if accepted:
            pending=directory/'consistency.npz';refined.save(pending);pending.replace(directory/'checkpoint.npz');selected=value
    if source_rows is not None:del model._c_refinement_rows
    score_expert_proof=None
    if best_epoch and key in ('B','C') and selector is None and candidate_measure is None and not original.meta.get('source_score_expert') and time.monotonic()<deadline-90:
        refined=backend(key).load(directory/'checkpoint.npz')
        ready=(key=='B' and refined.meta.get('source_rmse_kernel') and refined.meta.get('source_score_reference')) or (key=='C' and refined.meta.get('source_robust_native'))
        if ready and not refined.meta.get('source_score_expert') and not refined.meta.get('input_alignment'):
            from source_score_expert import initialize,select_amount
            tick=time.monotonic();initialize(key,refined,training['x'],training['y'])
            score_expert_proof=select_amount(key,refined,training,validation,before,plan,improves)
            score_expert_proof['fit_and_selection_seconds']=time.monotonic()-tick
            if score_expert_proof['accepted']:
                value=measure(key,refined,validation)
                if not improves(key,value,before,plan):raise ValueError('Score expert violated original host guard')
                pending=directory/'score-expert.npz';refined.save(pending);pending.replace(directory/'checkpoint.npz');selected=value
    sensor_repair_proof=None
    if key=='C' and best_epoch and selector is None and candidate_measure is None and not original.meta.get('c_sensor_repair'):
        refined=backend(key).load(directory/'checkpoint.npz')
        if refined.meta.get('source_score_expert') and not refined.meta.get('input_alignment'):
            from c_sensor_repair import initialize
            prior=dict(selected);initialize(refined,training['x']);value=measure(key,refined,validation)
            accepted=improves(key,value,before,plan) and value['rmse']<=prior['rmse']+1e-10
            sensor_repair_proof=dict(parent=prior,candidate=value,accepted=bool(accepted),source_only=True,quantile=.995,amount=.5)
            if accepted:
                refined.save(directory/'sensor-repair.npz');(directory/'sensor-repair.npz').replace(directory/'checkpoint.npz');selected=value
    source_prior_proof=None
    if key=='C' and best_epoch and selector is None and candidate_measure is None and not original.meta.get('c_noise_prior'):
        refined=backend(key).load(directory/'checkpoint.npz')
        if refined.meta.get('source_baseline_recovery') and not refined.meta.get('input_alignment'):
            from c_noise_prior import initialize as initialize_noise_prior
            from source_score_expert import parameter_footprint
            tick=time.monotonic();initialize_noise_prior(refined,training['x']);count=parameter_footprint(refined,{})
            source_prior_proof=dict(source_only=True,source_rows=len(training['y']),source_sha256=refined.meta['c_noise_prior']['source_sha256'],kmeans_iterations=refined.meta['c_noise_prior']['iterations'],seconds=time.monotonic()-tick,parameter_count=count,accepted=count<=99936)
            if count<=99936:
                refined.save(directory/'noise-prior.npz');(directory/'noise-prior.npz').replace(directory/'checkpoint.npz')
    baseline_floor_proof=None
    if key=='C' and best_epoch and not original.meta.get('c_baseline_floor'):
        refined=backend(key).load(directory/'checkpoint.npz')
        if refined.meta.get('source_baseline_recovery') and not refined.meta.get('input_alignment'):
            from c_rmse_consistency import initialize_baseline_floor
            from source_score_expert import parameter_footprint
            initialize_baseline_floor(refined);refined.validate()
            actual=measure(key,refined,validation);count=parameter_footprint(refined,{})
            accepted=count<=99936 and actual['rmse']<=selected['rmse']+1e-9
            baseline_floor_proof=dict(accepted=accepted,parameter_count=count,validation=actual,
                objective='worst_scenario_relative_to_original_C_baseline',configuration=refined.meta['c_baseline_floor'])
            if accepted:
                refined.save(directory/'baseline-floor.npz');(directory/'baseline-floor.npz').replace(directory/'checkpoint.npz');selected=actual
    result = dict(parent=before, selected=selected, best_epoch=best_epoch, epochs=len(trace),
                  dictionary_growth=dictionary_growth, source_view_proof=view_proof, source_noise_prior=source_prior_proof, source_baseline_floor=baseline_floor_proof,
                  nasa_guard_enforced=False,
                  reference_reproduction=bool(plan.get('reference_reproduction')),
                  migration_max_delta=delta, optimizer_preserved=True, trace=trace,
                  search_complete=stopped_early or len(trace) == plan['max_epochs'],
                  seconds=time.monotonic()-start, total_seconds=time.monotonic()-execution_start,
                  preparation_seconds=start-execution_start, budget_seconds=seconds,
                  group_source=training.get('group_source'),
                  grouped_augmentation_enabled=bool(any(plan.get(k, 0) for k in ('pair_weight','mixup_alpha','balance_power','group_mean_weight','aux_weight','group_dro'))))
    if key == 'B':
        result['life_range_diagnostics'] = dict(parent=parent_ranges, selected=selected_ranges,
                                               global_gain_with_range_regression_epochs=range_rejections,
                                               enforced='short_life_tolerance' in plan,
                                               tolerance=plan.get('short_life_tolerance'),
                                               scope='Life ranges are diagnostics; selection uses overall RMSE only')
    if source_refinement is not None:result['source_refinement']=source_refinement
    if consistency_proof is not None:result['consistency_proof']=consistency_proof
    if score_expert_proof is not None:result['score_expert_proof']=score_expert_proof
    if sensor_repair_proof is not None:result['sensor_repair_proof']=sensor_repair_proof
    write_json(directory/'training.json', result)
    if best_epoch:
        loaded = backend(key).load(directory/'checkpoint.npz')
        reloaded = candidate_measure(loaded) if candidate_measure else measure(key, loaded, validation)
        if any(not math.isclose(v, reloaded[k], rel_tol=1e-10, abs_tol=1e-10) for k,v in selected.items()):
            raise ValueError('Reloaded candidate metrics differ')
    return result


def host_values(key, summary):
    raw = summary.get('metrics', {}) if isinstance(summary, dict) else {}
    fields = ('macro_f1','accuracy') if key == 'A' else ('rmse','mae')
    value = {}
    for field in fields:
        aliases = [field] if key == 'A' else [field, field+('_minutes' if key == 'B' else '_cycles')]
        matches = [raw[k] for k in aliases if k in raw]
        if len(matches) != 1 or type(matches[0]) not in (int,float) or not math.isfinite(matches[0]) or matches[0] < 0:
            return None
        value[field] = matches[0]
    return value


def package_candidate(key, checkpoint, directory):
    """Build the complete declared prediction artifact, including its SDK entry.

    The host may serve this artifact with no other participant files available.
    Keep this explicit dependency list covered by isolated prediction tests.
    """
    source = Path(__file__).resolve().parent
    directory.mkdir()
    shutil.copy2(checkpoint, directory/'checkpoint.npz')
    names = ['__init__.py', 'model.py'] if key == 'A' else [
        '__init__.py', 'model.py', 'data.py', 'features.py',
        'rbf.py' if key == 'B' else 'residual.py']
    code_paths = ['harness.py', 'contest_submission.py', 'input_schema.py', 'model_decisions.py', 'continuation_policy.py', 'selection_rules.py', 'residual_branch.py', 'gas_pair.py', 'gas_experts.py', 'robust_training.py', 'stability_training.py', 'source_polynomial.py', 'fusion_training.py', 'gas_support_guard.py', 'gas_margin_heads.py']
    code_paths += [PACKAGES[key]+'/'+name for name in names]
    code_paths.append('numeric_runtime.py')
    code_paths.append('adaptive_policy.py')
    code_paths.append('stage_recovery.py')
    code_paths.append('condition_calibration.py')
    code_paths.append('state_statistics.py')
    code_paths.append('recovery_policy.py')
    code_paths.append('bounded_courses.py')
    code_paths.append('source_energy_correction.py')
    code_paths.append('source_life_risk.py')
    code_paths.append('risk_kernel_refinement.py')
    if key=='B':code_paths.append('source_rmse_kernel.py')
    if key in ('B','C'):code_paths.append('source_score_expert.py')
    if key=='C':code_paths.extend(['inactive_adapter.py','c_noise_adapter.py','c_noise_prior.py','c_prior_adapter.py','c_calibration_memory.py'])
    if key=='C':code_paths.append('score_leaf_refinement.py')
    if key=='B':
        code_paths.append('source_denoising.py')
        if (source/'_c_fast_native.so').is_file():code_paths.append('_c_fast_native.so')
    code_paths.append('source_risk_envelope.py')
    code_paths.append('validation_workspace.py')
    code_paths.append('recovery_grid.py')
    code_paths.append('source_quantile_trees.py')
    code_paths.append('gas_conditional_drift.py')
    code_paths.append('source_compensation.py')
    code_paths.append('source_support_guard.py')
    code_paths.append('source_baseline_recovery.py')
    if key=='C':code_paths.append('c_sensor_repair.py')
    if key=='C':code_paths.append('c_rmse_consistency.py')
    code_paths.append('source_robust_native.py')
    code_paths.append('c_native_source_views.json')
    code_paths.append('gas_ethylene_drift.py')
    code_paths.append('source_health_prototypes.py')
    code_paths.append('source_gas_pairs.py')
    code_paths.append('a_source_curriculum.py')
    code_paths.append('gas_source_views.py')
    if key=='A':code_paths.extend(['a_margin_guard.py','a_source_distribution.py','a_source_residual.py','a_execution_audit.py'])
    code_paths.append('source_spectral_mix.py')
    code_paths.append('source_anonymous_health.py')
    if key=='C':
        # A selected C artifact serves C checkpoints only. The full training
        # image retains these A/B helpers; their own packages are unchanged.
        other_tasks={'gas_pair.py','gas_experts.py','gas_support_guard.py','gas_margin_heads.py',
            'gas_conditional_drift.py','gas_ethylene_drift.py','source_gas_pairs.py','a_source_curriculum.py',
            'gas_source_views.py','source_polynomial.py','fusion_training.py','residual_branch.py',
            'source_energy_correction.py','source_life_risk.py','risk_kernel_refinement.py',
            'source_risk_envelope.py','source_spectral_mix.py'}
        code_paths=[name for name in code_paths if name not in other_tasks]
        code_paths.extend(['c_fast_predict.py','c_fast_input.py','c_fast_validate.py','c_checkpoint.py','c_serve.py'])
        if (source/'_c_fast_native.so').is_file():code_paths.append('_c_fast_native.so')
    for relative in code_paths:
        target = directory/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source/relative, target)
    # Preserve official SDK bytes. Including its runtime makes the candidate
    # importable without relying on a participant package from the full image.
    for path in sorted((source/'official-sdk/contest_harness').glob('*.py')):
        relative = 'contest_harness/'+path.name
        target = directory/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        code_paths.append(relative)
    code_paths = sorted(code_paths)
    actual = sorted(str(path.relative_to(directory)) for path in directory.rglob('*') if path.is_file())
    if actual != sorted(['checkpoint.npz']+code_paths) or len(actual) > 64:
        raise ValueError('Candidate files do not exactly match their declaration')
    return dict(checkpoint_paths=['checkpoint.npz'], code_paths=code_paths,
                predict_argv=['python3','-S','/app/c_serve.py','predict'] if key=='C' else ['python3', '/app/harness.py', 'predict'])


def parent_checkpoint(rnd):
    """Open only a declared checkpoint matching the host's required digest.

    File names and ordering are artifact metadata, not model identity. Resolve
    that identity in the manifest before asking the unmodified SDK to verify
    the selected file. A missing or corrupt selection never falls back to a
    different checkpoint or a directory search.
    """
    from contest_harness.errors import HarnessError
    names = rnd.parent.descriptor.get('checkpoint_paths')
    files = rnd.parent.receipt.get('files')
    expected = rnd.parent.checkpoint_sha256
    if not isinstance(expected, str):
        raise HarnessError('PARENT_CHECKPOINT_INVALID', 'Parent digest must be a string')
    expected = expected.removeprefix('sha256:')
    if (len(expected) != 64 or any(c not in '0123456789abcdef' for c in expected)
            or not isinstance(names, list) or not names
            or any(not isinstance(name, str) or not name for name in names)
            or len(set(names)) != len(names) or not isinstance(files, list)):
        raise HarnessError('PARENT_CHECKPOINT_INVALID', 'Invalid parent checkpoint declaration')
    matches = []
    for name in names:
        entries = [item for item in files if isinstance(item, dict) and item.get('path') == name]
        if len(entries) != 1:
            raise HarnessError('PARENT_CHECKPOINT_INVALID', 'Checkpoint needs exactly one manifest entry')
        digest = entries[0].get('sha256')
        if isinstance(digest, str) and digest.removeprefix('sha256:') == expected:
            matches.append(name)
    if not matches:
        raise HarnessError('PARENT_CHECKPOINT_NOT_DECLARED', 'No declared checkpoint matches the required parent digest')
    # Equal digests identify the same required bytes; use declaration order
    # when the artifact explicitly contains multiple identical copies.
    path = Path(rnd.parent.path(matches[0]))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected:
        raise HarnessError('PARENT_DIGEST_MISMATCH', 'Selected file differs from the required parent checkpoint')
    return path, digest


def compact_configuration(value):
    """Keep large fitted statistics in checkpoint/state, not the 64 KiB receipt."""
    if isinstance(value,dict):
        return {k:({'stored_in_state_or_checkpoint':True,
                    'sha256':hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()}
                   if k in ('projection_signature','_input_alignment','identity_backbone')
                   else compact_configuration(v)) for k,v in value.items()}
    if isinstance(value,list):return [compact_configuration(v) for v in value]
    return value


def train(rnd):
    started = time.monotonic()
    timings={}
    phase_started=started
    key = rnd.dataset_key
    if key not in PACKAGES or rnd.model_name != EXPECTED_MODEL:
        raise ValueError('Dataset or platform model binding differs')
    if not 1 <= rnd.round_index <= 10:
        raise ValueError('Round outside declared ten-round budget')
    if key=='C' and rnd.round_index>1:
        # Discard unreachable prior-round numeric buffers before loading inputs.
        import gc
        gc.collect()
    parent, digest = parent_checkpoint(rnd)
    model = backend(key).load(parent)
    expected_task = 'classification' if key == 'A' else 'regression'
    if model.meta['task'] != expected_task or rnd.task.get('task') != expected_task:
        raise ValueError('Task/checkpoint mismatch')
    training = rows_data(rnd.data.training_rows(), model)
    validation = rows_data(rnd.data.validation_rows(), model)
    if set(training['ids']) & set(validation['ids']):
        raise ValueError('Public training/validation IDs overlap')
    if training.get('group_membership_known') and validation.get('group_membership_known') and set(training['groups']) & set(validation['groups']):
        raise ValueError('Physical training/validation groups overlap')
    timings['input_load_seconds']=time.monotonic()-phase_started
    phase_started=time.monotonic()
    history = list(rnd.history())
    work = Path(os.environ.get('CONTEST_WORK', '/workspace'))/('round-'+uuid.uuid4().hex)
    work.mkdir(parents=True)
    state = Path(rnd.state_workspace(work/'state'))
    history_path = state/('history-'+key+'.json')
    import state_statistics
    local = state_statistics.restore(json.loads(history_path.read_text())) if history_path.exists() else []
    timings['history_restore_seconds']=time.monotonic()-phase_started
    phase_started=time.monotonic()
    plans = plans_for(key, model, training)
    baseline = measure(key, model, validation)
    if key=='A':
        from a_execution_audit import snapshot as a_path_snapshot
        a_path_before=a_path_snapshot(model,validation['x'])
    def remaining_seconds():
        return min(600., rnd.wall_seconds-(time.monotonic()-started)-45) if type(rnd.wall_seconds) in (int,float) else 600.
    stage = policy.projection(training, validation)
    import adaptive_policy, stage_recovery
    diagnosis = adaptive_policy.diagnose(key, training, validation, baseline, local, projection=stage)
    if key=='C':
        import condition_calibration
        condition_calibration.add_signature(model,training,diagnosis,local)
        from c_calibration_memory import add_signature as add_memory_signature
        add_memory_signature(model,training,diagnosis)
    plans = stage_recovery.offer(key,model,plans,diagnosis,local)
    if key=='C':plans=condition_calibration.offer(key,model,plans,diagnosis,local)
    plans = stage_recovery.active_plans(key,model,plans,validation)
    if key=='C':
        from c_prior_adapter import offer as offer_noise
        plans=offer_noise(key,model,plans,training)
        from c_calibration_memory import offer as offer_memory
        plans=offer_memory(model,plans,training,local)
    if key=='B':
        from source_denoising import offer as offer_denoising
        plans=offer_denoising(key,model,plans,training)
    assessment = policy.assessment(key, digest, stage, plans, local, remaining_seconds()) if stage else None
    assessment = adaptive_policy.enrich(key, assessment, local, diagnosis, model)
    evidence = json.loads((Path(__file__).parent/'route_knowledge.json').read_text())
    context = dict(dataset=key, round=rnd.round_index, parent_validation=baseline,
                   plans=plans, previous_experiments=local[-3:],
                   host_history=history[-3:], prior_local_research=evidence[key],
                   rule='Promote A on accuracy improvement with nonregressing Macro-F1. Otherwise retain parent. Platform evaluation is independent.')
    if key in ('B','C'):
        context['rule']='Promote B/C on overall RMSE improvement only. MAE, NASA score and life-range errors are diagnostics, not rejection gates. Otherwise retain parent. Platform evaluation is independent.'
    if assessment:
        context.update(continuation_policy=assessment,
                       parent_diagnostics=policy.diagnostics(key, model, validation))
        # Old development scores concern different data and routes. They are
        # not stopping targets for this host's current public projection.
        context['prior_local_research'] = {'scope':evidence[key]['scope'],
                                          'current_trial_routes':evidence[key]['current_trial_routes']}
    context = adaptive_policy.compact_context(context)
    # Histories are evidence only, never executable instructions; no credentials or raw rows.
    context_text = json.dumps(context, ensure_ascii=False, default=str)
    if len(context_text.encode('utf-8')) > 16000:
        context['host_history'] = [{'id':x['id']} for x in history[-3:]]
        context_text = json.dumps(context, ensure_ascii=False, default=str)
    if len(context_text.encode('utf-8')) > 16000:
        context['previous_experiments'] = [{k:r.get(k) for k in ('round','family','decision')} for r in local[-3:]]
        context_text = json.dumps(context, ensure_ascii=False, default=str)
    if len(context_text.encode('utf-8')) > 16000:
        raise ValueError('Planning context exceeds bounded request size; no paid call made')
    timings['diagnosis_seconds']=time.monotonic()-phase_started
    phase_started=time.monotonic()
    proposal, receipt, model_attempts = request_decision(
        rnd, context, plans, state/(key+'-round-'+str(rnd.round_index)+'-model-receipts.json'))
    timings['planning_seconds']=time.monotonic()-phase_started
    family = proposal['family']; selected_id = rnd.parent.artifact_id
    policy_reason = None
    if assessment:
        family, policy_reason = policy.choose(family, assessment, remaining_seconds())
    experiment_reason = proposal['reason']
    if assessment and family != proposal['family']:
        experiment_reason = 'Measured continuation policy: '+policy_reason+'; effective route '+family
    reason = policy_reason if family == 'retain_parent' and assessment else 'Model chose to retain parent'
    result = None; host_candidate = None; experiments=[]
    phase_started=time.monotonic()
    plan = plans.get(family)
    if plan:
        remaining = min(remaining_seconds(), assessment['route_seconds'].get(family, 600.))
        from bounded_courses import run as run_course
        result,experiments=run_course(key,model,training,validation,plan,family,work,max(0,remaining),
            execute=execute,routes=lambda m:plans_for(key,m,training),load=backend(key).load,
            measure=measure,improves=improves,parent_sha256=digest,projection=stage,
            diagnosis=diagnosis,round_index=rnd.round_index,plan_digest=policy.plan_digest)
        timings['experiments_seconds']=time.monotonic()-phase_started
        reason = 'Local validation gate failed; retain parent'
        if result and result['best_epoch']:
            phase_started=time.monotonic()
            candidate = work/'candidate'
            artifact = package_candidate(key, work/'checkpoint.npz', candidate)
            timings['packaging_seconds']=time.monotonic()-phase_started
            phase_started=time.monotonic()
            submitted = rnd.submit_candidate(candidate, hypothesis=experiment_reason,
                change_summary='Continue parent Adam/scalers using '+', '.join(x['family'] for x in experiments if x['accepted']),
                configuration=compact_configuration({'profile':key+'-Tuning','plan':plan,'local_validation':result['selected'],
                    'experiments':[{'family':x['family'],'plan':x['plan'],'training':x['training']} for x in experiments]}),
                seed=model.meta['seed'], **artifact)
            timings['candidate_host_rpc_seconds']=time.monotonic()-phase_started
            phase_started=time.monotonic()
            host_candidate = host_values(key, submitted.get('summary'))
            # Round.start does not promise current_validation. Selection uses
            # actual public validation above, rechecked after loading the saved
            # candidate. Host summaries remain evidence, not invented fields.
            reloaded = backend(key).load(candidate/'checkpoint.npz')
            reloaded_metrics = measure(key,reloaded,validation)
            if not improves(key,reloaded_metrics,baseline,plan):
                raise ValueError('Saved candidate failed public validation guard')
            timings['candidate_reload_verify_seconds']=time.monotonic()-phase_started
            selected_id = submitted['artifact_id']
            reason = ('Reloaded candidate improved measured public validation with secondary metric guard' if key=='A' else 'Reloaded candidate improved overall public-validation RMSE')
    record = dict(round=rnd.round_index, profile=key+'-Tuning', family=family,
                  proposed_family=proposal['family'], policy_reason=policy_reason,
                  policy_version=policy.VERSION if assessment else None,
                  diagnosis=diagnosis, route_evidence=assessment['route_evidence'],
                  experiments=experiments,timings=timings,
                  deferred_similar_failures=assessment.get('deferred_similar_failures',[]),
                  projection=stage, parent_validation=baseline,
                  plan_sha256=policy.plan_digest(plan) if plan else None,
                  parent_sha256=digest, model_binding=rnd.model_name, model_call_id=receipt.call_id, model_reply=receipt.text,
                  model_attempts=model_attempts,
                  model_reason=proposal['reason'], decision=reason, selected_artifact_id=selected_id,
                  host_candidate=host_candidate,
                  training=None if result is None else {k:v for k,v in result.items() if k not in ('trace','experiments')})
    if key=='A':
        selected_model=backend(key).load(candidate/'checkpoint.npz') if selected_id!=rnd.parent.artifact_id else backend(key).load(parent)
        record['method_execution']=dict(before=a_path_before,selected=a_path_snapshot(selected_model,validation['x']),
            residual_attempts=sum(bool(e['plan'].get('source_residual')) for e in experiments),
            residual_accepted=sum(bool(e['plan'].get('source_residual')) and e['accepted'] for e in experiments))
    local.append(record); write_json(history_path,state_statistics.compact(local,retain_first=True))
    if result:
        write_json(state/(key+'-round-'+str(rnd.round_index)+'.json'),state_statistics.compact(result,retain_first=False))
    timings['before_state_save_seconds']=time.monotonic()-started
    phase_started=time.monotonic()
    rnd.save_state(state)
    timings['state_host_rpc_seconds']=time.monotonic()-phase_started
    timings['before_finish_seconds']=time.monotonic()-started
    phase_started=time.monotonic()
    rnd.finish(selected_artifact_id=selected_id, hypothesis=experiment_reason,
               change_summary='Qwen route '+family+'; tested '+', '.join(x['family'] for x in experiments)+'; '+reason, reason=reason,
               configuration=compact_configuration({'profile':key+'-Tuning','plan':plan,'record':record}), seed=model.meta['seed'],
               history_ids=[item['id'] for item in history], model_call_ids=list(rnd.call_ids))
    timings['finish_rpc_seconds']=time.monotonic()-phase_started
    timings['round_wall_seconds']=time.monotonic()-started
    import sys
    print('round_timing '+json.dumps(timings,sort_keys=True),file=sys.stderr,flush=True)


@lru_cache(maxsize=3)
def cached_model(key, path):
    return backend(key).load(path)


def prediction_checkpoint(model_dir):
    """Resolve the host-selected file, independently of the SDK mount root.

    CONTEST_ARTIFACT_PATH names a checkpoint file, not an artifact directory.
    It is supplied by the host, never taken from a prediction sample. The SDK
    always passes /model, even when a runner exposes that file at another path
    or through a symlink. Do not infer containment from these two locations.
    """
    from contest_harness.errors import HarnessError
    selected = os.environ.get('CONTEST_ARTIFACT_PATH')
    if selected is not None and not selected.strip():
        raise HarnessError('PREDICTION_CHECKPOINT_INVALID', 'Host checkpoint path is empty')
    path = Path(selected) if selected is not None else Path('checkpoint.npz')
    if not path.is_absolute():
        path = Path(model_dir) / path
    try:
        path = path.resolve(strict=True)
        if not path.is_file():
            raise ValueError('Checkpoint path is not a regular file')
    except (OSError, RuntimeError, ValueError) as exc:
        raise HarnessError('PREDICTION_CHECKPOINT_INVALID', 'Selected checkpoint file is unavailable') from exc
    return path


@lru_cache(maxsize=3)
def prediction_model(key, model_dir, selected_path):
    """Resolve one immutable host selection once per serving process.

    The existing model cache already holds weights for this process. The cache
    key includes the host's selected path and mount root; input data never enter
    it. A new host selection is resolved and validated independently.
    """
    path=prediction_checkpoint(model_dir)
    return cached_model(key,str(path))


def predict(sample, model_dir):
    key = sample.dataset_key or os.environ.get('CONTEST_DATASET_KEY')
    if key not in PACKAGES:
        raise ValueError('Platform dataset prediction context required')
    model = prediction_model(key,str(model_dir),os.environ.get('CONTEST_ARTIFACT_PATH'))
    if sample.task != model.meta['task']:
        raise ValueError('Prediction task/feature mismatch')
    paths=model.meta.get('raw_paths',model.meta['paths']);values=None
    if key=='C':
        import c_fast_input
        if c_fast_input.supported(paths):values=c_fast_input.read(sample.inputs)
    if values is None:values=expected_values(sample.inputs,paths)
    output = model.predict(np.asarray([values],dtype=np.float64))[0]
    if key != 'A':
        return {'value':float(output)}
    # Preserve every model score exactly. The unmodified SDK validates output,
    # including its unique-top rule; this IO adapter never changes probabilities.
    return [{'label':label,'score':float(score)} for label,score in zip(model.meta['classes'],output)]
