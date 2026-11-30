"""Keep the inherited classifier for nonpositive source-positive response ratios.

Only public training establishes which response-ratio coordinates are strictly
positive. The frozen predictor shares immutable source heads and retains just
the mutable parent weights. Routing is independent for each query.
"""
import copy,hashlib,json
from collections import OrderedDict
import numpy as np
from stage_recovery import reference_model as restore_weights

KEY='a_margin_guard'
IMMUTABLE={'pairbank_coef','pairbank_variance','pairbank_values','drift_cond_coef','ethylene_cond_coef'}
MARKER='_a_shared_metadata'
_PREFIXES=OrderedDict()

def digest(value):
    try:raw=np.asarray(value,dtype='<f8').tobytes()
    except (TypeError,ValueError):raw=json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()

def compact_meta(value,path=()):
    # Fixed source geometry stays in the live checkpoint once. Margin centers
    # may later be appended; the anchor retains precisely its old prefix.
    if isinstance(value,list) and (len(value)>16 or any(isinstance(v,(list,dict)) for v in value)):
        return {MARKER:dict(path=list(path),length=len(value),sha256=digest(value),
            prefix=len(path)==4 and path[:2]==('gas_margin_heads','heads') and path[-1]=='centers')}
    if isinstance(value,dict):return {k:compact_meta(v,path+(k,)) for k,v in value.items()}
    return copy.deepcopy(value)

def expand_meta(value,model,verify=False):
    if isinstance(value,dict) and MARKER in value:
        if set(value)!={MARKER}:raise ValueError('Invalid shared metadata marker')
        ref=value[MARKER]
        if set(ref)!={'path','length','sha256','prefix'} or not isinstance(ref['path'],list) or not ref['path'] or KEY in ref['path']:
            raise ValueError('Invalid shared metadata reference')
        current=model.meta
        for token in ref['path']:
            if not isinstance(current,dict) or not isinstance(token,str) or token not in current:raise ValueError('Missing shared metadata')
            current=current[token]
        n=ref['length']
        if type(n) is not int or n<=0 or not isinstance(current,list) or (len(current)<n if ref['prefix'] else len(current)!=n):raise ValueError('Shared metadata shape changed')
        if ref['prefix']:
            if len(ref['path'])!=4 or ref['path'][:2]!=['gas_margin_heads','heads'] or ref['path'][-1]!='centers':raise ValueError('Invalid shared prefix')
            cachekey=(id(current),n)
            if cachekey not in _PREFIXES:
                while len(_PREFIXES)>=32:_PREFIXES.popitem(last=False)
                _PREFIXES[cachekey]=(current,current[:n])
            current=_PREFIXES[cachekey][1]
        if verify and digest(current)!=ref['sha256']:raise ValueError('Frozen source metadata changed')
        return current
    if isinstance(value,dict):return {k:expand_meta(v,model,verify) for k,v in value.items()}
    return value

def reference_model(model,full,cached=True):
    return restore_weights(model,dict(full,meta=expand_meta(full['meta'],model,verify=not cached)),cached=cached)

def effective_count(model):
    state=model.meta.get(KEY)
    return sum(v.size for v in model.params.values())+(sum(np.asarray(v).size for v in state['reference']['params'].values()) if state else 0)

def initialize(model,x):
    if model.meta.get(KEY):return
    if model.meta.get('input_alignment') or not model.meta.get('source_gas_pairs'):
        raise ValueError('Ratio guard requires an unaligned inherited source bank')
    x=np.asarray(x);indices=np.arange(1,128,8);minimum=x[:,indices].min(0)
    indices=indices[minimum>0];minimum=minimum[minimum>0]
    if not len(indices):return
    fixed=IMMUTABLE&set(model.params)
    reference=dict(meta=compact_meta(model.meta),
        params={k:v.tolist() for k,v in model.params.items() if k not in fixed},
        shared_sha256={k:hashlib.sha256(model.params[k].tobytes()).hexdigest() for k in fixed})
    model.meta[KEY]=dict(version=1,positive_indices=indices.tolist(),source_positive_min=minimum.tolist(),
        fit_rows=len(x),reference=reference)
    validate(model)

def validate(model):
    state=model.meta.get(KEY)
    if state is None:return
    if not isinstance(state,dict) or set(state)!={'version','positive_indices','source_positive_min','fit_rows','reference'} or state['version']!=1:
        raise ValueError('Invalid ratio guard schema')
    indices=state['positive_indices'];minimum=np.asarray(state['source_positive_min'],dtype=float)
    if not isinstance(indices,list) or not indices or indices!=sorted(set(indices)) or any(type(i) is not int or i not in range(1,128,8) for i in indices):
        raise ValueError('Invalid ratio guard coordinates')
    if minimum.shape!=(len(indices),) or not np.isfinite(minimum).all() or np.any(minimum<=0) or type(state['fit_rows']) is not int or state['fit_rows']<512:
        raise ValueError('Invalid ratio guard source evidence')
    full=state['reference']
    if not isinstance(full,dict) or set(full)!={'meta','params','shared_sha256'} or KEY in full['meta'] or 'input_alignment' in full['meta']:
        raise ValueError('Invalid ratio guard reference')
    _PREFIXES.clear()
    reference_meta=expand_meta(full['meta'],model,verify=True)
    if reference_meta.get('classes')!=model.meta.get('classes') or reference_meta.get('paths')!=model.meta.get('paths'):
        raise ValueError('Ratio guard schema mismatch')
    shared=full['shared_sha256']
    later=set()
    if model.meta.get('a_source_distribution') and not reference_meta.get('a_source_distribution'):
        from a_source_distribution import NAMES
        later=set(NAMES)
    if model.meta.get('a_source_residual') and not reference_meta.get('a_source_residual'):
        from a_source_residual import NAMES
        later.update(NAMES)
    if set(shared)-IMMUTABLE or set(shared)&set(full['params']) or set(shared)|set(full['params'])!=set(model.params)-later:
        raise ValueError('Incomplete ratio guard reference')
    for name,digest in shared.items():
        if hashlib.sha256(model.params[name].tobytes()).hexdigest()!=digest:raise ValueError('Frozen source head changed')
    anchor=reference_model(model,full,cached=False)
    anchor.first={k:np.zeros_like(v) for k,v in anchor.params.items()};anchor.second={k:np.zeros_like(v) for k,v in anchor.params.items()}
    anchor.validate()
    if effective_count(model)>=100000:raise ValueError('Ratio guard exceeds parameter budget')

def predict(model,x):
    x=np.asarray(x)
    if x.ndim!=2 or x.shape[1]!=128 or not np.isfinite(x).all():raise ValueError('Invalid gas feature matrix')
    state=model.meta[KEY];mask=np.any(x[:,state['positive_indices']]<=0,axis=1)
    if not mask.any():return model._predict_unguarded(x)
    reference=reference_model(model,state['reference'])
    if mask.all():return reference._predict_native(x)
    out=np.empty((len(x),len(model.meta['classes'])))
    out[mask]=reference._predict_native(x[mask]);out[~mask]=model._predict_unguarded(x[~mask])
    return out
