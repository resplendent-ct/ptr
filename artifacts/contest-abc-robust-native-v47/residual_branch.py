"""Source-fitted polynomial residual, jointly trained with the inherited MLP.

Features use current vibration statistics only. All feature selection/scaling is
fit on training rows. The new matrix starts at zero and retains its own Adam age.
"""
import numpy as np
from numeric_runtime import array, triangle_indices


def raw_features(x, kind):
    if kind == 'life_physical':
        if x.ndim != 2 or x.shape[1] != 34:
            raise ValueError('Expected 17 paired vibration statistics')
        log = np.sign(x)*np.log1p(np.abs(x))
        channels = log.reshape(-1, 2, 17)
        ratios = channels[:, 0]-channels[:, 1]
        energy = channels[:, :, :3]-channels[:, :, :3].mean(2, keepdims=True)
        return np.concatenate([log, ratios, energy.reshape(-1, 6)], axis=1)
    if kind == 'life_poly':
        return np.concatenate([x, np.sign(x)*np.log1p(np.abs(x))], axis=1)
    raise ValueError('Unknown residual feature kind')


def standard(x):
    mean, scale = x.mean(0), x.std(0)
    scale[scale < 1e-10] = 1.
    return mean, scale


def features(x, state):
    raw = raw_features(x, state['kind'])
    z = np.clip((raw-array(state['mean']))/array(state['scale']), -6., 6.)[:, state['indexes']]
    i, j = triangle_indices(z.shape[1])
    values = np.concatenate([z, z[:, i]*z[:, j]], axis=1)
    values = (values-array(state['poly_mean']))/array(state['poly_scale'])
    return np.concatenate([values, np.ones((len(x), 1))], axis=1)


def output_and_derivative(values, state):
    cap = state.get('output_cap_normalized', 0.)
    if not cap:
        return values, np.ones_like(values)
    transformed = np.tanh(values / cap)
    return cap * transformed, 1. - transformed ** 2


def initialize(model, x, y, spec):
    if model.meta.get('residual_branch'):
        return  # Resume the exact inherited feature map and trained output.
    raw = raw_features(x, spec['kind'])
    mean, scale = standard(raw); z = np.clip((raw-mean)/scale, -6., 6.)
    correlation = np.abs((z-z.mean(0)).T@(y-y.mean()))/np.maximum(z.std(0), 1e-8)
    indexes = np.argsort(-correlation, kind='stable')[:spec.get('count', 20)]
    selected = z[:, indexes]; i, j = triangle_indices(len(indexes))
    pm, ps = standard(np.concatenate([selected, selected[:, i]*selected[:, j]], axis=1))
    state = dict(version=1, kind=spec['kind'], raw_size=x.shape[1],
                 mean=mean.tolist(), scale=scale.tolist(), steps=0,
                 learning_rate=spec['learning_rate'], indexes=indexes.tolist(),
                 poly_mean=pm.tolist(), poly_scale=ps.tolist(), size=len(pm)+1)
    state['output_cap_normalized'] = spec.get('output_cap_minutes', 0.) / model.meta['target_scale']
    state['l2'] = spec.get('l2', .003)
    for group in (model.params, model.first, model.second):
        group['residual_w'] = np.zeros((state['size'], 1), dtype=np.float64)
    model.meta['residual_branch'] = state
    model.meta['parameter_count'] = sum(a.size for a in model.params.values())
    model.validate()


def validate(state, raw_size, classes):
    if not isinstance(state, dict) or state.get('version') != 1 or state.get('raw_size') != raw_size:
        raise ValueError('Invalid residual state')
    kind = state.get('kind')
    for field in ('output_cap_normalized', 'l2'):
        value = state.get(field, 0.)
        if type(value) not in (int, float) or not np.isfinite(value) or value < 0:
            raise ValueError('Invalid residual bound or regularizer')
    if classes or kind not in ('life_poly', 'life_physical') or (kind == 'life_physical' and raw_size != 34):
        raise ValueError('Residual task mismatch')
    if type(state.get('steps')) is not int or state['steps'] < 0:
        raise ValueError('Invalid residual optimizer age')
    if type(state.get('learning_rate')) not in (float, int) or not 0 < state['learning_rate'] <= .1:
        raise ValueError('Invalid residual learning rate')
    dim = 57 if kind == 'life_physical' else 2*raw_size
    for field in ('mean', 'scale'):
        a = np.asarray(state.get(field), dtype=float)
        if a.shape != (dim,) or not np.isfinite(a).all() or (field == 'scale' and np.any(a <= 0)):
            raise ValueError('Invalid residual source normalization')
    ix = state.get('indexes')
    if not isinstance(ix, list) or not 1 <= len(ix) <= min(40, dim) or any(type(i) is not int or not 0 <= i < dim for i in ix) or len(set(ix)) != len(ix):
        raise ValueError('Invalid source-selected polynomial indexes')
    size = len(ix)+len(ix)*(len(ix)+1)//2+1
    for field in ('poly_mean', 'poly_scale'):
        a = np.asarray(state.get(field), dtype=float)
        if a.shape != (size-1,) or not np.isfinite(a).all() or (field == 'poly_scale' and np.any(a <= 0)):
            raise ValueError('Invalid polynomial normalization')
    if type(state.get('size')) is not int or state['size'] != size:
        raise ValueError('Invalid residual feature count')
    return size
