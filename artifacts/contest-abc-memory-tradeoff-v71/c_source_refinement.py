"""Regularized leaf updates fitted only to current source-training examples."""
import ctypes
import hashlib
import mmap
import numpy as np

SEED = 490081
MAX_ROWS = 65536

def mapped_empty(shape):
    """Scratch pages unmap when the last array reference is released."""
    size=int(np.prod(shape))*np.dtype(np.float64).itemsize
    return np.ndarray(shape,dtype=np.float64,buffer=mmap.mmap(-1,size))

def concatenate_source(first,second):
    result=mapped_empty((len(first)+len(second),)+first.shape[1:])
    result[:len(first)]=first;result[len(first):]=second
    return result

def shuffle_source_rows(features,targets,order):
    """Preserve the specified row order without allocating another full matrix."""
    import c_fast_predict
    library=getattr(c_fast_predict,'_library',None)
    run=getattr(library,'c_permute_source_rows',None) if library is not None else None
    if run is not None and features.dtype==targets.dtype==np.float64 and features.flags.c_contiguous and targets.flags.c_contiguous and features.flags.writeable and targets.flags.writeable:
        indices=np.ascontiguousarray(order,dtype=np.int64)
        if features.ndim!=2 or targets.shape!=(len(features),) or indices.shape!=(len(features),):raise ValueError('Invalid source permutation shape')
        run.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_size_t,ctypes.c_size_t]
        run.restype=ctypes.c_int
        if run(features.ctypes.data,targets.ctypes.data,indices.ctypes.data,len(features),features.shape[1]):return features,targets
    return features[order],targets[order]


def prepare(model, inputs, features, residual_targets):
    from source_support_guard import reference
    indices = np.random.default_rng(SEED).choice(len(inputs), min(MAX_ROWS, len(inputs)), replace=False)
    x=mapped_empty((len(indices),inputs.shape[1]));np.take(inputs,indices,axis=0,out=x,mode='clip')
    f=mapped_empty((len(indices),features.shape[1]));np.take(features,indices,axis=0,out=f,mode='clip')
    y = residual_targets[indices] + reference(model, x, bounded=False)
    digest = hashlib.sha256()
    for value in (x, f, y):
        digest.update(memoryview(value).cast('B'))
        value.flags.writeable = False
    return dict(x=x, features=f, y=y, sha256=digest.hexdigest())


def leaf_indices(features, forest):
    """Numeric traversal; the optional C library and fallback return node IDs."""
    import c_fast_predict
    nodes = np.asarray(forest['nodes'], dtype=np.float64)
    roots = np.asarray(forest['roots'], dtype=np.float64)
    count = len(nodes)
    dtype = np.uint16 if count <= 65535 else np.uint32
    result = np.empty((len(roots), len(features)), dtype=dtype)
    library = getattr(c_fast_predict, '_library', None)
    run = getattr(library, 'c_forest_trees', None) if library is not None else None
    packed_run = getattr(library, 'c_packed_forest_trees', None) if library is not None else None
    if packed_run is not None:
        nodes = c_fast_predict.pack_nodes(forest['nodes'])
        run = packed_run
    if run is not None:
        run.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t,
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_int, ctypes.c_double, ctypes.c_void_p]
        run.restype = None
        identifiers = np.arange(count, dtype=np.float64)
        buffer = np.empty(len(features))
        for i in range(len(roots)):
            run(features.ctypes.data, len(features), features.shape[1], nodes.ctypes.data,
                roots[i:i+1].ctypes.data, identifiers.ctypes.data, 1, 0., buffer.ctypes.data)
            result[i] = buffer
        return result
    feature, left, right = (nodes[:, i].astype(np.intp) for i in range(3))
    for i, root in enumerate(roots.astype(np.intp)):
        position = np.full(len(features), root, dtype=np.intp)
        active = np.arange(len(features))
        while len(active):
            active = active[left[position[active]] >= 0]
            at = position[active]
            position[active] = np.where(features[active, feature[at]] <= nodes[at, 3], left[at], right[at])
        result[i] = position
    return result


def refine(model, source):
    from source_support_guard import outside, reference
    x, features, targets = source['x'], source['features'], source['y']
    state = model.meta['source_robust_native']
    if state.get('refinement'):
        raise ValueError('Source refinement already applied')
    if model.meta['source_support_guard']['steps'] - state['start_steps'] < state['ramp_epochs']:
        raise ValueError('Source refinement requires a mature native mixture')
    raw = reference(model, x, bounded=False)
    logits=model.backbone_logits(model.normalized(x))
    base = np.maximum(0., logits[:, 0] * model.meta['target_scale'] + model.meta['target_mean'])
    cap = model.meta['source_support_guard']['cap']
    mask = outside(model, x)
    base[mask] = np.minimum(raw[mask], cap)
    amount = state['maximum']
    target = (targets - (1.-amount) * base) / amount
    forest = state['forest']
    original = model.params['c_native_values']
    values = original.copy()
    leaves = leaf_indices(features, forest)
    total = np.zeros(len(x))
    for indices in leaves:
        total += values[indices]
    fitted = raw + forest['intercept'] + total
    rate, ridge, passes = .1, 1000., 2
    import c_fast_predict
    library = getattr(c_fast_predict, '_library', None)
    native = getattr(library, 'c_leaf_refine', None) if library is not None else None
    completed = False
    if native is not None and leaves.dtype == np.uint16:
        native.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int]
        native.restype = ctypes.c_int
        completed = bool(native(leaves.ctypes.data, len(leaves), len(x), len(values),
            original.ctypes.data, values.ctypes.data, target.ctypes.data, fitted.ctypes.data,
            cap, rate, ridge, passes))
    if not completed:
        for _ in range(passes):
            for indices in leaves:
                error = target - np.clip(fitted, 0., cap)
                active = ((fitted > 0.) & (fitted < cap)).astype(float)
                counts = np.bincount(indices, weights=active, minlength=len(values))
                gradient = np.bincount(indices, weights=active*error, minlength=len(values))
                delta = rate * (gradient - ridge*(values-original)) / (counts+ridge)
                delta[counts == 0] = 0.
                values += delta
                fitted += delta[indices]
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite source refinement')
    model.params['c_native_values'] = values
    state['version'] = 4
    state['refinement'] = dict(seed=SEED, rows=len(x), rate=rate, ridge=ridge,
        passes=passes, loss='current_mixture_squared_error', source_sha256=source['sha256'])
    model.validate()
    return dict(state['refinement'], maximum_leaf_change=float(np.max(abs(values-original))))
