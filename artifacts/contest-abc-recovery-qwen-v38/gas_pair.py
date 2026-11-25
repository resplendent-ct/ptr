"""Trainable source-only pair metric alongside the inherited gas backbone.

Zero initial fusion preserves the parent. Training excludes a source example's
exact feature matches from its kernel references, and retains all Adam state.
Prediction redistributes only the original pair's probability mass.
"""
import numpy as np
from numeric_runtime import array as fixed_array

NAMES = ('Ethanol', 'Acetaldehyde')


def shape(x):
    if x.ndim != 2 or x.shape[1] != 128 or not np.isfinite(x).all():
        raise ValueError('Expected finite gas sensor features')
    logs = np.log(np.maximum(np.abs(x), 1e-6)).reshape(-1, 16, 8)
    return (logs[:, :, 2:] - logs[:, :, :1]).reshape(-1, 96)


def softmax(z):
    value = np.exp(z-z.max(1, keepdims=True))
    return value/value.sum(1, keepdims=True)


def initialize(model, x, y, spec):
    if model.meta.get('gas_pair'):
        return
    classes = model.meta['classes']; pair = [classes.index(name) for name in NAMES]
    z = shape(x); centers, labels = [], []
    # At most 256 distinct source shapes per class; content order is stable.
    for value, cls in enumerate(pair):
        unique = np.unique(z[y == cls], axis=0)
        if len(unique) < 2:
            raise ValueError('Pair training needs at least two distinct source shapes per class')
        if len(unique) > 256:
            unique = unique[np.linspace(0, len(unique)-1, 256, dtype=int)]
        centers.extend(unique.tolist()); labels.extend([value]*len(unique))
    c = np.asarray(centers); labels = np.asarray(labels)
    distance = ((c[:, None]-c[None, :])**2).mean(2)
    same = labels[:, None] == labels[None, :]; np.fill_diagonal(same, False)
    temperature = max(float(np.median(np.where(same, distance, np.inf).min(1)))/4, 1e-5)
    model.meta['gas_pair'] = dict(version=1, pair=pair, centers=centers, labels=labels.tolist(),
                                 temperature=temperature, strength=0., steps=0,
                                 ramp_epochs=spec['ramp_epochs'], learning_rate=spec['learning_rate'],
                                 l2=spec.get('l2', .01))
    for group in (model.params, model.first, model.second):
        group['pair_theta'] = np.zeros(96, dtype=np.float64)
    model.meta['parameter_count'] = sum(v.size for v in model.params.values())
    model.validate()


def validate(state, classes, theta):
    if not isinstance(state, dict) or state.get('version') != 1 or state.get('pair') != [classes.index(n) for n in NAMES]:
        raise ValueError('Invalid gas pair configuration')
    centers = np.asarray(state.get('centers'), dtype=float); labels = np.asarray(state.get('labels'))
    if centers.ndim != 2 or centers.shape[1] != 96 or not 4 <= len(centers) <= 512 or not np.isfinite(centers).all():
        raise ValueError('Invalid pair references')
    if labels.shape != (len(centers),) or labels.dtype.kind not in 'iu' or set(labels.tolist()) != {0, 1} or min(np.bincount(labels)) < 2:
        raise ValueError('Invalid pair source classes')
    if type(state.get('preserve_strength', False)) is not bool:
        raise ValueError('Invalid fusion preservation mode')
    if type(state.get('steps')) is not int or state['steps'] < 0 or type(state.get('ramp_epochs')) is not int or not 1 <= state['ramp_epochs'] <= 64:
        raise ValueError('Invalid pair training age')
    for name, lower, upper in [('temperature', 0., 1e6), ('learning_rate', 0., .1), ('l2', 0., 10.)]:
        value = state.get(name)
        if type(value) not in (float, int) or not lower < value <= upper:
            raise ValueError('Invalid pair numeric state')
    if type(state.get('strength')) not in (float, int) or not 0 <= state['strength'] <= 1 or np.any(np.abs(theta) > np.log(4)+1e-12):
        raise ValueError('Invalid pair fusion or metric')


def scores(z, model, *, exclude_matches=False, gradient=False):
    state = model.meta['gas_pair']; centers = fixed_array(state['centers']); labels = fixed_array(state['labels'])
    squared = (z[:, None]-centers[None, :])**2
    components = squared*np.exp(model.params['pair_theta'])[None, None, :]/(96*state['temperature'])
    logits = -components.sum(2)
    if exclude_matches:
        logits[np.all(z[:, None] == centers[None, :], axis=2)] = -np.inf
    result, within = [], []
    for cls in (0, 1):
        mask = labels == cls; values = logits[:, mask]; maximum = values.max(1, keepdims=True)
        count = np.isfinite(values).sum(1)
        if np.any(count == 0):
            raise ValueError('No distinct source reference after self-exclusion')
        exponent = np.exp(values-maximum)
        result.append(maximum[:, 0]+np.log(exponent.sum(1))-np.log(count))
        if gradient:
            within.append((mask, exponent/exponent.sum(1, keepdims=True)))
    return (np.stack(result, 1), components, within) if gradient else np.stack(result, 1)


def fit_epoch(model, x, y):
    state = model.meta['gas_pair']; pair = state['pair']; use = np.isin(y, pair)
    source = x[use]; target = (y[use] == pair[1]).astype(int)
    if len(source) == 0:
        return 0.
    counts = np.bincount(target, minlength=2); weights = 1/np.maximum(counts[target], 1)
    weights /= weights.sum(); grad = np.zeros(96); loss = 0.
    for start in range(0, len(source), 128):
        sub = source[start:start+128]; expected = target[start:start+128]; weight = weights[start:start+128]
        evidence, components, within = scores(shape(sub), model, exclude_matches=True, gradient=True)
        _, logits = model.forward(model.normalized(sub))
        evidence += logits[:, pair]  # Current inherited backbone evidence, not validation labels.
        prob = softmax(evidence); delta = prob.copy(); delta[np.arange(len(sub)), expected] -= 1
        delta *= weight[:, None]
        loss -= float((weight*np.log(np.maximum(prob[np.arange(len(sub)), expected], 1e-300))).sum())
        for cls, (mask, conditional) in enumerate(within):
            grad -= np.einsum('ij,ijk->k', delta[:, cls, None]*conditional, components[:, mask])
    grad += state['l2']*model.params['pair_theta']
    grad *= min(1., 5/max(float(np.linalg.norm(grad)), 1e-12))
    state['steps'] += 1; t = state['steps']; name = 'pair_theta'
    model.first[name] = .9*model.first[name]+.1*grad
    model.second[name] = .999*model.second[name]+.001*grad*grad
    model.params[name] -= state['learning_rate']*(model.first[name]/(1-.9**t))/(np.sqrt(model.second[name]/(1-.999**t))+1e-8)
    model.params[name] = np.clip(model.params[name], -np.log(4), np.log(4))
    if not state.get('preserve_strength', False):
        state['strength'] = min(1., t/state['ramp_epochs'])
    return loss


def predict(model, x, base):
    state = model.meta['gas_pair']
    if state['strength'] == 0:
        return base
    pair = state['pair']; indices = np.flatnonzero(np.isin(base.argmax(1), pair)); result = base.copy()
    for start in range(0, len(indices), 128):
        sub = indices[start:start+128]
        evidence = np.log(np.maximum(base[sub][:, pair], 1e-300))+state['strength']*scores(shape(x[sub]), model)
        result[np.ix_(sub, pair)] = base[sub][:, pair].sum(1, keepdims=True)*softmax(evidence)
    return result
