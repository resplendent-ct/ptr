"""Optional compiled C arithmetic; fitted state stays in the selected checkpoint."""
import ctypes
from collections import OrderedDict
from pathlib import Path
import numpy as np

_P=ctypes.POINTER(ctypes.c_double)
_pointer_fields=('condition','guard','recovery','mean','scale','w1','b1','w2','b2',
    'ref_mean','ref_scale','ref_w1','ref_b1','ref_w2','ref_b2','rec_nodes','rec_roots','rec_values','rec_weights',
    'native_nodes','native_roots','native_values','rec_refined_values')
class Context(ctypes.Structure):
    _fields_=[(n,_P) for n in _pointer_fields]+[(n,ctypes.c_int) for n in ('hidden','ref_hidden','rec_trees','native_trees','digits')]+[(n,ctypes.c_double) for n in ('target_mean','target_scale','ref_target_mean','ref_target_scale','cap','rec_intercept','native_intercept')]
class Store:
    def __init__(self):self.entries=OrderedDict()
    def __deepcopy__(self,memo):return None

def ensure_store(model):
    store=getattr(model,'_c_fast_context',None)
    if store is None:model._c_fast_context=Store()
try:
    _library=ctypes.CDLL(str(Path(__file__).with_name('_c_fast_native.so')))
    _run=_library.c_predict_v50
    _run.argtypes=[ctypes.POINTER(Context),_P,ctypes.c_size_t,ctypes.c_double,ctypes.c_double,ctypes.c_double,_P]
    _run.restype=None
except (OSError,AttributeError):
    _library=None
    _run=None
_forest_run=getattr(_library,'c_forest_parallel',None) if _run is not None else None
if _forest_run is not None:
    _forest_run.argtypes=[_P,ctypes.c_size_t,ctypes.c_size_t,_P,_P,_P,ctypes.c_int,ctypes.c_double,_P]
    _forest_run.restype=None
_packed_forest_run=getattr(_library,'c_packed_forest_parallel',None) if _run is not None else None
if _packed_forest_run is not None:
    _packed_forest_run.argtypes=[_P,ctypes.c_size_t,ctypes.c_size_t,ctypes.c_void_p,_P,_P,ctypes.c_int,ctypes.c_double,_P]
    _packed_forest_run.restype=None

def pack_nodes(rows):
    matrix=np.asarray(rows,dtype=np.float64)
    packed=np.zeros(len(matrix),dtype=[('threshold','<f8'),('left','<i4'),('right','<i4'),('feature','<i4'),('padding','<i4')])
    packed['threshold']=matrix[:,3];packed['left']=matrix[:,1];packed['right']=matrix[:,2];packed['feature']=matrix[:,0]
    return packed

def _condition(c):
    return np.concatenate([np.asarray(c[k]).reshape(-1) for k in ('setting_indices','sensor_indices','setting_mean','setting_scale','centers','sensor_mean','sensor_scale')]).astype(np.float64)

def prepare(model):
    m=model.meta;p=model.params;s=m['source_support_guard'];r=m['source_baseline_recovery'];n=m['source_robust_native'];ctx=Context();keep=[]
    # Retain live pointers only. A converted copy would stop reflecting later
    # in-place updates, so unusual array layouts use the ordinary predictor.
    if any(a.dtype!=np.float64 or not a.flags.c_contiguous for a in (model.mean,model.scale,*p.values())):return None
    def add(name,value):
        v=np.ascontiguousarray(value,dtype=np.float64);keep.append(v);setattr(ctx,name,v.ctypes.data_as(_P))
    add('condition',_condition(m['condition_state']))
    add('guard',np.r_[_condition(s['condition']),np.asarray(s['precision']).ravel(),s['bounds']])
    add('recovery',np.concatenate([np.asarray(r[k]).reshape(-1) for k in ('lower','upper','constant_mask','padding','max_distance','bins')]))
    for name in ('mean','scale'):add(name,getattr(model,name));add('ref_'+name,p['c_support_'+name])
    for name in ('w1','b1','w2','b2'):add(name,p[name]);add('ref_'+name,p['c_support_'+name])
    for prefix,state,weight in [('rec',r,'c_recovery_values'),('native',n,'c_native_values')]:
        for key in ('nodes','roots'):
            value=state['forest'][key]
            cached=(getattr(model,'_packed_forest_tables',None) or {}).get(id(value)) if key=='nodes' else None
            add(prefix+'_'+key,cached[1] if cached is not None and cached[0] is value else value)
        add(prefix+'_values',p[weight]);setattr(ctx,prefix+'_trees',len(state['forest']['roots']));setattr(ctx,prefix+'_intercept',state['forest']['intercept'])
    add('rec_weights',p['c_recovery_weights'])
    if r.get('refinement'):add('rec_refined_values',p['c_recovery_refined_values'])
    ctx.hidden=m['hidden'];ctx.ref_hidden=s['hidden'];ctx.digits=r.get('feature_round_digits',-1)
    ctx.target_mean=m['target_mean'];ctx.target_scale=m['target_scale'];ctx.ref_target_mean=s['target_mean'];ctx.ref_target_scale=s['target_scale'];ctx.cap=s['cap']
    ctx.keepalive=keep
    return ctx

def _context(model):
    m=model.meta
    sources=(m['condition_state'],m['source_support_guard'],m['source_baseline_recovery'],m['source_robust_native'],model.mean,model.scale,*model.params.values())
    signature=tuple(id(a) for a in sources)
    ensure_store(model);entries=model._c_fast_context.entries
    if signature not in entries:
        ctx=prepare(model)
        while len(entries)>=8:entries.popitem(last=False)
        entries[signature]=(sources,ctx)
    else:ctx=entries[signature][1];entries.move_to_end(signature)
    return ctx

def forest_predict(model,x,kind):
    if _run is None or _forest_run is None or len(x)<256 or not model.meta.get('source_robust_native'):return None
    if kind not in ('rec','refined','native'):raise ValueError('Invalid C forest kind')
    x=np.ascontiguousarray(x,dtype=np.float64)
    if x.ndim!=2 or x.shape[1]!=(74 if kind=='native' else 53) or not np.isfinite(x).all():raise ValueError('Invalid C forest features')
    ctx=_context(model)
    if ctx is None:return None
    refined=kind=='refined'
    if refined:kind='rec'
    values=ctx.rec_refined_values if refined else getattr(ctx,kind+'_values')
    if not values:return None
    out=np.empty(len(x))
    if _packed_forest_run is not None:
        packed=getattr(ctx,kind+'_packed_nodes',None)
        if packed is None:
            state=model.meta['source_baseline_recovery' if kind=='rec' else 'source_robust_native']
            packed=pack_nodes(state['forest']['nodes']);setattr(ctx,kind+'_packed_nodes',packed)
        _packed_forest_run(x.ctypes.data_as(_P),len(x),x.shape[1],packed.ctypes.data,getattr(ctx,kind+'_roots'),values,getattr(ctx,kind+'_trees'),getattr(ctx,kind+'_intercept'),out.ctypes.data_as(_P))
    else:
        _forest_run(x.ctypes.data_as(_P),len(x),x.shape[1],getattr(ctx,kind+'_nodes'),getattr(ctx,kind+'_roots'),values,getattr(ctx,kind+'_trees'),getattr(ctx,kind+'_intercept'),out.ctypes.data_as(_P))
    return out

def predict(model,x,*,force=False):
    m=model.meta
    if _run is None or (not force and len(x)>8) or not m.get('source_robust_native') or m.get('residual_state') or any(m.get(k) for k in ('source_compensation','source_health','source_anonymous_health')):return None
    if m.get('feature_transform')!='condition_sensors' or len(model.mean)!=51:return None
    x=np.ascontiguousarray(x,dtype=np.float64)
    if x.ndim!=2 or x.shape[1]!=24 or not np.isfinite(x).all():raise ValueError('Invalid C query')
    ctx=_context(model)
    if ctx is None:return None
    s=m['source_support_guard'];r=m['source_baseline_recovery'];n=m['source_robust_native'];age=s['steps']
    bound=min(1.,age/s['ramp_epochs']);recovery=min(1.,max(0.,(age-r['start_steps'])/8.));native=n['maximum']*min(1.,max(0.,(age-n['start_steps'])/n['ramp_epochs']))
    result=np.empty(len(x));_run(ctypes.byref(ctx),x.ctypes.data_as(_P),len(x),bound,recovery,native,result.ctypes.data_as(_P));return result
