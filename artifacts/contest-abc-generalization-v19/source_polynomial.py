"""Source-only direct polynomial expert with damped ridge updates.

The inherited MLP and Adam continue on their original objective. This small
parallel branch starts with zero influence and learns only source labels. Its
fixed 10% influence is research configuration, not a validation-fitted gate.
"""
import numpy as np


def standard(x):
    mean, scale = x.mean(0), x.std(0)
    scale[scale < 1e-12] = 1.
    return mean, scale


def features(model, x):
    s = model.meta['source_polynomial']
    z = ((model.normalized(x)-s['mean'])/s['scale'])[:, s['indexes']]
    i, j = np.triu_indices(z.shape[1])
    p = np.concatenate([z, z[:, i]*z[:, j]], axis=1)
    p = (p-s['poly_mean'])/s['poly_scale']
    return np.concatenate([p, np.ones((len(x), 1))], axis=1)


def initialize(model, x, y, spec):
    if model.meta.get('source_polynomial'):
        return  # Exact feature map and coefficients survive subsequent rounds.
    if model.meta['task'] != 'regression' or x.shape[1] != 34:
        raise ValueError('Source polynomial is a B-only research branch')
    raw = model.normalized(x); mean, scale = standard(raw)
    z = (raw-mean)/scale
    # Matches the source-only diagnostic; no validation labels enter this map.
    corr = np.abs(z.T@(y-y.mean()))
    indexes = np.argsort(corr, kind='stable')[-spec.get('count', 20):]
    z = z[:, indexes]; i, j = np.triu_indices(len(indexes))
    pm, ps = standard(np.concatenate([z, z[:, i]*z[:, j]], axis=1))
    state = dict(version=1, input_size=raw.shape[1], mean=mean.tolist(),
                 scale=scale.tolist(), indexes=indexes.tolist(),
                 poly_mean=pm.tolist(), poly_scale=ps.tolist(), size=len(pm)+1,
                 alpha=float(spec.get('alpha', 1000.)), mode=spec.get('mode', 'direct'), steps=0,
                 strength=0., max_strength=float(spec.get('strength', .1)),
                 ramp_epochs=8, damping=.5)
    model.meta['source_polynomial'] = state
    for group in (model.params, model.first, model.second):
        group['poly_w'] = np.zeros((state['size'], 1), dtype=np.float64)
    model.meta['parameter_count'] = sum(v.size for v in model.params.values())
    model.validate()


def validate(s, input_size):
    if not isinstance(s, dict) or s.get('version') != 1 or s.get('input_size') != input_size:
        raise ValueError('Invalid source polynomial schema')
    ix = s.get('indexes')
    if not isinstance(ix, list) or not 1 <= len(ix) <= 40 or len(set(ix)) != len(ix) or any(type(i) is not int or not 0 <= i < input_size for i in ix):
        raise ValueError('Invalid polynomial indexes')
    size = len(ix)+len(ix)*(len(ix)+1)//2+1
    if s.get('size') != size:
        raise ValueError('Invalid polynomial size')
    for k, n in [('mean', input_size), ('scale', input_size), ('poly_mean', size-1), ('poly_scale', size-1)]:
        a = np.asarray(s.get(k), dtype=float)
        if a.shape != (n,) or not np.isfinite(a).all() or ('scale' in k and np.any(a <= 0)):
            raise ValueError('Invalid polynomial source scaling')
    for k in ('alpha', 'damping', 'strength', 'max_strength'):
        if type(s.get(k)) not in (int, float) or not np.isfinite(s[k]):
            raise ValueError('Invalid polynomial numeric state')
    if s.get('mode', 'direct') not in ('direct', 'residual'):raise ValueError('Unknown polynomial objective')
    limit = 1. if s.get('mode') == 'residual' else .25
    if not s['alpha'] > 0 or not 0 < s['damping'] <= 1 or not 0 <= s['strength'] <= s['max_strength'] <= limit:
        raise ValueError('Invalid polynomial regularization or strength')
    if type(s.get('steps')) is not int or s['steps'] < 0 or type(s.get('ramp_epochs')) is not int or s['ramp_epochs'] < 1:
        raise ValueError('Invalid polynomial optimizer age')
    return size


def fit_epoch(model, x, y):
    s = model.meta['source_polynomial']
    # Cache is process-local only. Saved state contains all inference/resume data.
    cache = getattr(model, '_polynomial_cache', None)
    if cache is None or cache[0] is not x or cache[1] is not y:
        phi = features(model, x)
        target = (y-model.meta['target_mean'])/model.meta['target_scale']
        regularizer = np.eye(phi.shape[1])*s['alpha']; regularizer[-1, -1] = 0.
        gram = phi.T@phi+regularizer
        optimum = np.linalg.solve(gram, phi.T@target[:, None])
        cache = (x, y, phi, target, optimum, gram)
        model._polynomial_cache = cache
    _, _, phi, target, optimum, gram = cache
    if s.get('mode') == 'residual':
        base = np.maximum(0., model.forward(model.normalized(x))[1][:, 0]*model.meta['target_scale']+model.meta['target_mean'])
        target = (y-base)/model.meta['target_scale']
        optimum = np.linalg.solve(gram, phi.T@target[:, None])
    model.params['poly_w'] += s['damping']*(optimum-model.params['poly_w'])
    s['steps'] += 1
    s['strength'] = s['max_strength']*min(1., s['steps']/s['ramp_epochs'])
    error = (phi@model.params['poly_w'])[:, 0]-target
    return float(np.mean(error**2))


def combine(model, x, base):
    s = model.meta['source_polynomial']
    if s['strength'] == 0.:
        return base
    direct = (features(model, x)@model.params['poly_w'])[:, 0]
    if s.get('mode') == 'residual':
        return np.maximum(0., base+s['strength']*direct*model.meta['target_scale'])
    direct = direct*model.meta['target_scale']+model.meta['target_mean']
    return np.maximum(0., (1.-s['strength'])*base+s['strength']*direct)
