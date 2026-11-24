"""Bounded, process-local caches of fixed checkpoint metadata.

Only list-backed geometry is cached, never weights or predictions. Training
replaces geometry lists; model validation clears all caches before checking
in-place edits. Caches are not part of the checkpoint or optimizer state.
"""
from collections import OrderedDict
import numpy as np

_CACHE = OrderedDict()
_BYTES = 0
_LIMIT = 32 * 1024 * 1024


def clear():
    global _BYTES
    _CACHE.clear()
    _BYTES = 0


def _remember(key, sources, value, size):
    global _BYTES
    if size <= _LIMIT:
        while _CACHE and (_BYTES + size > _LIMIT or len(_CACHE) >= 128):
            _, (_, _, old_size) = _CACHE.popitem(last=False)
            _BYTES -= old_size
        _CACHE[key] = (sources, value, size)
        _BYTES += size
    return value


def array(source, dtype=None):
    if isinstance(source, np.ndarray):
        return np.asarray(source, dtype=dtype)
    key = ('array', id(source), None if dtype is None else np.dtype(dtype).str)
    cached = _CACHE.get(key)
    if cached is not None:
        _CACHE.move_to_end(key)
        return cached[1]
    value = np.asarray(source, dtype=dtype)
    value.flags.writeable = False
    return _remember(key, (source,), value, value.nbytes)


def forest(state):
    nodes, roots = state['nodes'], state['roots']
    key = ('forest', id(nodes), id(roots))
    cached = _CACHE.get(key)
    if cached is not None:
        _CACHE.move_to_end(key)
        return cached[1]
    matrix = np.asarray(nodes, dtype=np.float64)
    value = (np.asarray(roots, dtype=np.intp),
             matrix[:, 0].astype(np.intp), matrix[:, 1].astype(np.intp),
             matrix[:, 2].astype(np.intp), matrix[:, 3].copy())
    for item in value:
        item.flags.writeable = False
    return _remember(key, (nodes, roots), value, sum(v.nbytes for v in value))


def predict_forest(x, state, values, *, ordered):
    """Traverse all trees together; preserve each caller's summation order."""
    if ordered and len(x) >= 256:
        compiled = compiled_forest(x, state, values)
        if compiled is not None:
            return compiled
    roots, feature, left, right, threshold = forest(state)
    result = np.empty(len(x), dtype=np.float64)
    if ordered and len(x) >= 256:
        # Large training batches are cheaper one tree at a time: do not build
        # a samples-by-trees matrix. Keep the same ordered additions.
        result.fill(state['intercept'])
        for root in roots:
            position = np.full(len(x), root, dtype=np.intp)
            active = np.arange(len(x))
            while len(active):
                at = position[active]
                leaf = left[at] < 0
                ids = active[leaf]
                result[ids] += values[position[ids]]
                active = active[~leaf]
                at = position[active]
                choose_left = x[active, feature[at]] <= threshold[at]
                position[active] = np.where(choose_left, left[at], right[at])
        return result
    for start in range(0, len(x), 256):
        q = x[start:start+256]
        position = np.broadcast_to(roots, (len(q), len(roots))).copy()
        rows = np.arange(len(q))[:, None]
        for _ in range(len(feature)):
            active = left[position] >= 0
            if not active.any():
                break
            choose_left = q[rows, feature[position]] <= threshold[position]
            position = np.where(active, np.where(choose_left, left[position], right[position]), position)
        else:
            raise ValueError('Tree traversal did not terminate')
        leaf_values = values[position]
        if ordered:
            # The regression implementation adds intercept, then trees in order.
            sums = np.empty((len(q), len(roots)+1), dtype=np.float64)
            sums[:, 0] = state['intercept']
            sums[:, 1:] = leaf_values
            np.add.accumulate(sums, axis=1, out=sums)
            result[start:start+len(q)] = sums[:, -1]
        else:
            result[start:start+len(q)] = state['intercept'] + leaf_values.sum(1)
    return result


def compiled_forest(x, state, values):
    """Use the pinned sklearn numeric traversal; never deserialize estimators.

    Leaf values are copied afresh on every call so updates cannot leave stale
    predictions. Structure caches retain source objects and use the same bound.
    """
    try:
        from sklearn.ensemble._hist_gradient_boosting.predictor import TreePredictor
        from sklearn.ensemble._hist_gradient_boosting.common import PREDICTOR_RECORD_DTYPE
    except ImportError:
        return None
    key=('compiled_forest',id(state['nodes']),id(state['roots']))
    cached=_CACHE.get(key)
    if cached is None:
        roots,feature,left,right,threshold=forest(state)
        predictors=[];size=0
        for start,end in zip(roots,list(roots[1:])+[len(feature)]):
            nodes=np.zeros(end-start,dtype=PREDICTOR_RECORD_DTYPE)
            nodes['feature_idx']=feature[start:end]
            nodes['num_threshold']=threshold[start:end]
            leaf=left[start:end]<0;nodes['is_leaf']=leaf
            nodes['left']=np.where(leaf,0,left[start:end]-start)
            nodes['right']=np.where(leaf,0,right[start:end]-start)
            empty=np.zeros((0,8),dtype=np.uint32)
            predictors.append((int(start),int(end),TreePredictor(nodes,empty,empty)))
            size+=nodes.nbytes
        _remember(key,(state['nodes'],state['roots']),predictors,size)
    else:
        predictors=cached[1];_CACHE.move_to_end(key)
    x=np.ascontiguousarray(x,dtype=np.float64)
    result=np.full(len(x),state['intercept'],dtype=np.float64)
    empty=np.zeros((0,8),dtype=np.uint32);mapping=np.zeros(x.shape[1],dtype=np.uint32)
    for start,end,predictor in predictors:
        predictor.nodes['value']=values[start:end]
        result+=predictor.predict(x,empty,mapping,1)
    return result
