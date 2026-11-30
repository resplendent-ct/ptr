"""Bounded, process-local caches of fixed checkpoint metadata.

Only list-backed geometry is cached, never weights or predictions. Training
replaces geometry lists; model validation clears all caches before checking
in-place edits. Caches are not part of the checkpoint or optimizer state.
"""
from collections import OrderedDict
from functools import lru_cache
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


def squared_norms(source):
    """Reuse only fixed list-backed reference geometry, never query arrays."""
    if not isinstance(source,list):
        value=np.asarray(source)
        return (value*value).sum(1)
    key=('squared_norms',id(source))
    cached=_CACHE.get(key)
    if cached is not None:
        _CACHE.move_to_end(key)
        return cached[1]
    value=array(source);norms=(value*value).sum(1);norms.flags.writeable=False
    return _remember(key,(source,),norms,norms.nbytes)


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
    if 0<len(x)<=8:
        if ordered:
            direct=native_ordered_forest(x,state,values)
            if direct is not None:return direct
        packed=packed_forest(x,state,values,ordered=ordered)
        if packed is not None:return packed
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


def packed_forest(x,state,values,*,ordered):
    """Evaluate a small batch of all trees in one compiled numeric traversal.

    A balanced routing prefix uses an internal tree-index column, independent
    of sample IDs, order or other requests. Each row-tree pair then traverses
    its original numeric tree. Float64 splits and the original tree addition
    order are preserved. Values are refreshed on EVERY call, never memoized.
    """
    try:
        from sklearn.ensemble._hist_gradient_boosting.predictor import TreePredictor
        from sklearn.ensemble._hist_gradient_boosting.common import PREDICTOR_RECORD_DTYPE
    except ImportError:
        return None
    key=('packed_forest',id(state['nodes']),id(state['roots']),x.shape[1])
    cached=_CACHE.get(key)
    if cached is None:
        roots,feature,left,right,threshold=forest(state)
        count=len(roots);offset=count-1
        nodes=np.zeros(len(feature)+offset,dtype=PREDICTOR_RECORD_DTYPE)
        native=nodes[offset:];leaf=left<0
        native['feature_idx']=feature;native['num_threshold']=threshold;native['is_leaf']=leaf
        native['left']=np.where(leaf,0,left+offset);native['right']=np.where(leaf,0,right+offset)
        cursor=0
        def route(lo,hi):
            nonlocal cursor
            if lo==hi:return int(roots[lo])+offset
            pos=cursor;cursor+=1;mid=(lo+hi)//2
            nodes[pos]['feature_idx']=x.shape[1];nodes[pos]['num_threshold']=mid
            nodes[pos]['left']=route(lo,mid);nodes[pos]['right']=route(mid+1,hi)
            return pos
        assert route(0,count-1)==0 and cursor==offset
        empty=np.zeros((0,8),dtype=np.uint32);mapping=np.zeros(x.shape[1]+1,dtype=np.uint32)
        value=(TreePredictor(nodes,empty,empty),offset,count,empty,mapping)
        _remember(key,(state['nodes'],state['roots']),value,nodes.nbytes+mapping.nbytes)
    else:
        value=cached[1];_CACHE.move_to_end(key)
    predictor,offset,count,empty,mapping=value
    predictor.nodes['value'][offset:]=values
    query=np.empty((len(x),count,x.shape[1]+1),dtype=np.float64)
    query[:,:,:-1]=x[:,None,:];query[:,:,-1]=np.arange(count)
    leaves=predictor.predict(query.reshape(-1,x.shape[1]+1),empty,mapping,1).reshape(len(x),count)
    if ordered:
        sums=np.empty((len(x),count+1),dtype=np.float64);sums[:,0]=state['intercept'];sums[:,1:]=leaves
        np.add.accumulate(sums,axis=1,out=sums)
        return sums[:,-1]
    return state['intercept']+leaves.sum(axis=1)


@lru_cache(maxsize=32)
def triangle_indices(width):
    """Immutable polynomial index geometry; no samples or weights cached."""
    result=np.triu_indices(width)
    for item in result:item.flags.writeable=False
    return result


@lru_cache(maxsize=1)
def _ordered_tree_kernel():
    import ctypes
    from pathlib import Path
    try:
        library=ctypes.CDLL(str(Path(__file__).with_name('_c_fast_native.so')))
        run=library.c_forest_rows
        run.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_size_t,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_double,ctypes.c_void_p]
        run.restype=None
        return library,run
    except (OSError,AttributeError):return None


def native_ordered_forest(x,state,values):
    """Use the existing numeric kernel without building a row-by-tree query.

    Fitted structures are cached; current leaf arrays are passed on every call.
    The intercept and tree contributions retain their original addition order.
    """
    kernel=_ordered_tree_kernel()
    if kernel is None:return None
    q=np.ascontiguousarray(x,dtype=np.float64)
    nodes=array(state['nodes'],dtype=np.float64);roots=array(state['roots'],dtype=np.float64)
    leaves=np.ascontiguousarray(values,dtype=np.float64);out=np.empty(len(q))
    kernel[1](q.ctypes.data,len(q),q.shape[1],nodes.ctypes.data,roots.ctypes.data,leaves.ctypes.data,len(roots),state['intercept'],out.ctypes.data)
    return out
