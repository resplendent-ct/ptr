"""Train-only sensor views inspired by domain style mixing, not a MixStyle replica."""
import copy,hashlib
import numpy as np

RAMP_KEYS=('gas_margin_heads','gas_support_guard','gas_conditional_drift','gas_ethylene_drift','source_gas_pairs')


def ramp_snapshot(model,advance_branches=()):
    if (not isinstance(advance_branches,(list,tuple)) or len(set(advance_branches))!=len(advance_branches)
            or any(name not in RAMP_KEYS or not model.meta.get(name) for name in advance_branches)):
        raise ValueError('Unknown or absent ramp branch')
    return {name:{k:copy.deepcopy(v) for k,v in model.meta[name].items()
                  if k in ('steps','strength','global_adaptation')}
            for name in RAMP_KEYS if model.meta.get(name) and name not in advance_branches}


def restore_ramps(model,snapshot):
    # These are mixture schedules, not network/Adam epoch or optimizer counters.
    for name,state in snapshot.items():model.meta[name].update(copy.deepcopy(state))


def source_views(training,spec,seed):
    x=np.asarray(training['x']);y=np.asarray(training['y'])
    mode=spec['mode'];probability=spec.get('probability',.5)
    if x.ndim!=2 or x.shape[1]!=128 or not np.isfinite(x).all():raise ValueError('Sensor views require finite 16x8 inputs')
    if mode not in ('style_mix','sensor_dropout') or not 0<probability<=1:raise ValueError('Invalid sensor view mode')
    rng=np.random.default_rng(np.random.SeedSequence([int(seed),2901]))
    ids=np.flatnonzero(rng.random(len(x))<probability);view=x[ids].reshape(-1,16,8).copy()
    if mode=='style_mix':
        # Anonymous style quartiles are fitted on source features only. Pair
        # within a class across quartiles where possible; no row IDs are used.
        q=x.reshape(-1,16,8);style=np.log(np.maximum(abs(q[:,:,0]),1e-6))
        z=(style-style.mean(0))/np.maximum(style.std(0),1e-6)
        _,_,vt=np.linalg.svd(z,full_matrices=False);axis=z@vt[0]
        groups=np.searchsorted(np.quantile(axis,[.25,.5,.75]),axis)
        maximum=spec.get('maximum_log_gain',.2)
        if not 0<maximum<=.4:raise ValueError('Invalid source gain bound')
        partners=[];cross=0
        for i in ids:
            pool=np.flatnonzero((y==y[i])&(groups!=groups[i]))
            if len(pool):cross+=1
            else:pool=np.flatnonzero(y==y[i])
            partners.append(int(rng.choice(pool)))
        partners=np.asarray(partners,dtype=int)
        gain=np.clip(.25*(style[partners]-style[ids]),-maximum,maximum)
        factors=np.exp(gain)
        view[:,:,0]*=factors;view[:,:,2:]*=factors[:,:,None]
        assert np.array_equal(view[:,:,1],q[ids,:,1])
        assert np.array_equal(y[partners],y[ids])
        details=dict(same_class_pairs=True,cross_style_pairs=cross,maximum_log_gain=float(abs(gain).max()) if len(gain) else 0.)
    else:
        median=np.median(x,axis=0).reshape(16,8);sensors=rng.integers(0,16,len(ids))
        view[np.arange(len(ids)),sensors]=median[sensors]
        details=dict(replaced_blocks_per_view=1,reference='source_median_only')
    result=dict(training,x=np.concatenate([x,view.reshape(-1,128)]),y=np.concatenate([y,y[ids]]))
    proof=dict(mode=mode,original_rows=len(x),added_rows=len(ids),seed=int(seed),
               transformed_sha256=hashlib.sha256(view.astype('<f8').tobytes()).hexdigest(),
               uses_validation=False,uses_inference_metadata=False,**details)
    return result,proof


def continuation_routes(model):
    """All parents with a source bank keep their inherited correction strength."""
    if not model.meta.get('source_gas_pairs'):return {}
    base=dict(hidden=model.meta['hidden'],class_weights=[1.]*6,input_dropout=0.,
              learning_rate=.0001,fusion_anchor=5.,margin_fit_maximum=2048,
              margin_kernel_geometry='rkhs',margin_step_size=.001,hold_inherited_ramps=True,
              pair_preserve_strength=True,fixed_endpoint=False,max_epochs=18,min_epochs=6,
              min_selection_epoch=1,patience=6)
    routes={'hold_clean':base,
            'source_style_mix':dict(base,source_views=dict(mode='style_mix',probability=.5,maximum_log_gain=.2)),
            'sensor_dropout':dict(base,source_views=dict(mode='sensor_dropout',probability=.5))}
    routes['anchored_recovery']=dict(base,learning_rate=.001,fusion_anchor=20.,max_epochs=18,min_epochs=18,patience=18)
    if model.meta['source_gas_pairs']['steps']<model.meta['source_gas_pairs']['ramp_epochs']:
        routes['mature_pair_bank']=dict(base,max_epochs=12,advance_ramp_branches=['source_gas_pairs'])
    drift=[k for k in ('gas_conditional_drift','gas_ethylene_drift') if model.meta.get(k)]
    if drift and any(model.meta[k]['steps']<model.meta[k]['ramp_epochs'] for k in drift):
        routes['mature_drift']=dict(base,max_epochs=12,advance_ramp_branches=drift)
    return routes
