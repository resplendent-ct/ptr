"""Measured, stage-aware experiment eligibility. Never uses hidden data or row IDs.

Choosing an experiment and promoting its weights are separate decisions. A model
may propose retention, but an unmeasured eligible route receives a bounded probe;
promotion still requires the original parent-relative metric guards.
"""
import hashlib
import json

import numpy as np

VERSION = 'continuation-v44'
MIN_TRAINING_SECONDS = 15.


def plan_digest(plan):
    return hashlib.sha256(json.dumps(dict(policy_version=VERSION, plan=plan), sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def split_digest(data):
    # A multiset digest ignores anonymous IDs and ordering, but includes targets
    # and duplicate multiplicity. No row values are sent to the planning model.
    x = np.asarray(data['x'], dtype='<f8')
    y = np.asarray(data['y'], dtype='<f8')
    if x.ndim != 2 or y.shape != (len(x),) or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Invalid public projection for fingerprint')
    rows = [hashlib.sha256(row.tobytes() + target.tobytes()).digest()
            for row, target in zip(x, y)]
    digest = hashlib.sha256(str(x.shape).encode())
    for row in sorted(rows):
        digest.update(row)
    return digest.hexdigest()


def projection(training, validation):
    result = dict(train_sha256=split_digest(training), validation_sha256=split_digest(validation),
                train_rows=len(training['y']), validation_rows=len(validation['y']))
    # Membership affects training. Hash partitions, not identifiers, so harmless
    # renaming/reordering does not invalidate history; regrouping does.
    groups = training.get('groups')
    result['physical_groups_available'] = bool(training.get('group_membership_known'))
    if result['physical_groups_available']:
        if groups is None or np.asarray(groups).shape != (len(training['y']),):
            raise ValueError('Invalid physical-group projection')
        # Build membership once instead of rescanning every row per engine.
        members={}
        for i,g in enumerate(np.asarray(groups).tolist()):members.setdefault(g,[]).append(i)
        partitions = [split_digest(dict(x=training['x'][ids], y=training['y'][ids]))
                      for ids in members.values()]
        result['training_partition_sha256'] = hashlib.sha256(''.join(sorted(partitions)).encode()).hexdigest()
    return result


def assessment(key, parent_sha256, data, plans, history, seconds):
    digests = {name: plan_digest(plan) for name, plan in plans.items()}
    attempted = set()
    last_trial = {}
    from recovery_policy import trials
    experiments=trials(history)
    for record in experiments:
        training = record.get('training')
        if not isinstance(training, dict) or training.get('epochs', 0) <= 0:
            continue
        family = record.get('family')
        if record.get('projection') == data:
            last_trial[family] = record.get('round', 0)
        if (record.get('parent_sha256') == parent_sha256
                and record.get('projection') == data
                and record.get('plan_sha256') == digests.get(family)
                and training.get('search_complete', False)):
            attempted.add(family)
    preferred = (['capacity64','shape_pair','margin_features','source_gas_pairs','conditional_drift','margin_C50_damped','margin_C100_damped','fusion_lr2e-06','fusion_lr1e-05','fusion_lr2e-05','shape_experts', 'balanced_continuation', 'capacity64', 'gain_robust', 'frequency_balance',
                  'dropout_continuation', 'clean_polish'] if key == 'A'
                 else ['source_risk_envelope','source_life_risk','risk_kernel_refine','risk_continue','source_energy_correction','energy_continue','source_spectral_mix','spectral_continue','quantile_trees','quantile_continue','physical_residual', 'log_physics', 'clean_polish', 'late_penalty'] if key == 'B'
                 else ['condition_capacity', 'source_anonymous_health', 'source_compensation', 'engine_pairs', 'condition_mixup', 'clean_polish', 'late_penalty'])
    priority = {family: i for i, family in enumerate(preferred)}
    if key=='A':priority['margin_source_recovery']=-1
    if key=='C':priority.update(inactive_source_adapter=-2,conditional_memory=-1,native_mixture_continue=-3)
    if key=='B':priority['source_gaussian_denoising']=-1
    if key=='B':priority['spectral_cap_continuation']=-1
    eligible = sorted((name for name in plans if name not in attempted),
                      key=lambda name: (last_trial.get(name, -1), priority.get(name, 99), name))
    required=[]
    if key in ('A','B'):
        required=[name for name in eligible if plans[name].get('structural_prerequisite')]
        if required:eligible=required
    if key == 'C' and plans.get('condition_capacity',{}).get('structural_prerequisite') and 'condition_capacity' in eligible:
        eligible=['condition_capacity']
    if (key=='C' and 'native_mixture_continue' in eligible
            and not any(name in eligible for name in ('sensor_recalibration','inactive_source_adapter','conditional_memory'))):
        # A mature fixed-tree mixture has never been optimized by ordinary
        # backbone continuation. Measure the new route before repeating those
        # routes; actual weight promotion still requires the same public gate.
        eligible=['native_mixture_continue']
    if key == 'B' and 'risk_kernel_refine' in eligible and 'spectral_cap_continuation' not in eligible and 'sensor_recalibration' not in eligible and 'source_risk_envelope' not in eligible and 'source_gaussian_denoising' not in eligible:
        # Measure source refit before repeating previously unproductive tiny updates.
        eligible=['risk_kernel_refine']
    if key == 'B':
        successful=[r for r in experiments if (r.get('training') or {}).get('best_epoch')]
        # Follow current model prerequisites and measured successes, never a
        # round-number script that can force a known unproductive clean probe.
        desired=None
        if not successful and 'log_physics' in eligible:desired='log_physics'
        elif successful and successful[-1].get('family')=='physical_residual' and 'log_physics' in eligible:desired='log_physics'
        elif 'physical_residual' in eligible and 'quantile_trees' not in plans:desired='physical_residual'
        if desired:eligible=[desired]+[name for name in eligible if name!=desired]
    previous = next((r for r in reversed(history) if r.get('projection')), None)
    unchanged = previous is not None and previous['projection'] == data
    skips = 0
    for record in reversed(history):
        if record.get('training') is not None:
            break
        skips += 1
    affordable = seconds >= MIN_TRAINING_SECONDS
    reason = ('insufficient_training_time' if not affordable else
              'all_routes_measured_on_same_parent_and_projection' if not eligible else
              'unmeasured_routes_available')
    return dict(version=VERSION, projection=data, parent_sha256=parent_sha256,
                required_prerequisites=required,
                projection_changed=previous is not None and not unchanged,
                consecutive_skipped_rounds=skips, attempted_routes=sorted(attempted),
                eligible_routes=eligible, plan_sha256=digests,
                retain_allowed=not eligible or not affordable, status=reason,
                training_seconds_available=max(0., seconds),
                instruction='Choose an eligible experiment. Retention is allowed only when retain_allowed is true. '
                            'An experiment is not a promotion. High past scores do not establish a stopping target. '
                            'A premature retain or repeated exhausted route is replaced by the first eligible probe; '
                            'weights are promoted only after same-projection parent-relative measurement.')


def choose(proposed, policy, seconds):
    if seconds < MIN_TRAINING_SECONDS:
        return 'retain_parent', 'insufficient_training_time'
    eligible = policy['eligible_routes']
    if not eligible:
        return 'retain_parent', 'all_routes_measured_on_same_parent_and_projection'
    if proposed in eligible:
        return proposed, 'model_selected_eligible_experiment'
    return eligible[0], ('premature_retain_replaced_by_probe' if proposed == 'retain_parent'
                         else 'already_measured_route_replaced_by_probe')


def regression_ranges(prediction, target):
    """Validation-only diagnostics using fixed physical-unit-independent bands."""
    error = prediction - target
    ranges = []
    for lo, hi in [(0, 30), (30, 240), (240, float('inf'))]:
        mask = (target >= lo if lo == 0 else target > lo) & (target <= hi)
        if mask.any():
            e = error[mask]
            ranges.append(dict(lower=lo, upper=None if not np.isfinite(hi) else hi,
                               samples=int(mask.sum()), rmse=float(np.sqrt(np.mean(e**2))),
                               mae=float(np.mean(abs(e))), bias=float(e.mean())))
    return ranges


def ranges_preserved(value, parent):
    if len(value) != len(parent):
        return False
    return all(all(a[k] == b[k] for k in ('lower', 'upper', 'samples')) and
               a['rmse'] <= b['rmse'] + 1e-9 and a['mae'] <= b['mae'] + 1e-9
               for a, b in zip(value, parent))


def diagnostics(key, model, data):
    prediction = model.predict(data['x'])
    if key == 'A':
        cm = np.zeros((len(model.meta['classes']),) * 2, dtype=np.int64)
        np.add.at(cm, (data['y'], prediction.argmax(1)), 1)
        denominator = cm.sum(0) + cm.sum(1)
        f1 = np.divide(2 * np.diag(cm), denominator, out=np.zeros(len(cm)), where=denominator > 0)
        recall = np.divide(np.diag(cm), cm.sum(1), out=np.zeros(len(cm)), where=cm.sum(1) > 0)
        return dict(classes=model.meta['classes'], support=cm.sum(1).tolist(),
                    per_class_f1=f1.tolist(), per_class_recall=recall.tolist(), confusion=cm.tolist())
    error = prediction - data['y']
    ranges = regression_ranges(prediction, data['y'])
    return dict(target_quantiles=np.quantile(data['y'], [0, .25, .5, .75, 1]).tolist(),
                bias=float(error.mean()), life_ranges=ranges,
                physical_groups_available=bool(data.get('group_membership_known')),
                physical_group_count=len(np.unique(data['groups'])) if data.get('group_membership_known') else 0)
