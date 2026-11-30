"""Fit a conservative recovery correction using only source training rows.

The original recovery stays intact. Its refined alternative may only reduce
strong-anomaly predictions whose inherited raw forecast exceeds the source
95th target percentile. Prediction never uses batch statistics or row IDs.
"""
import hashlib
import numpy as np

NAME='c_recovery_refined_values'
SEED=500201
ROWS_PER_KIND=12000

def initialize(model,x,y):
    state=model.meta['source_baseline_recovery']
    if state.get('refinement'):return
    from source_support_guard import reference
    from source_baseline_recovery import analyze,features
    from c_source_refinement import leaf_indices
    if len(x)!=len(y) or x.ndim!=2 or x.shape[1]!=24 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Invalid recovery source rows')
    rng=np.random.default_rng(SEED);scale=x.std(0);center=x.mean(0)
    sensors=np.zeros(24,dtype=bool);sensors[model.meta['source_support_guard']['condition']['sensor_indices']]=True
    queries=[];targets=[]
    for kind in ('offset','gain','noise','sparse','student_noise','drop_sensor'):
        ids=rng.choice(len(x),min(ROWS_PER_KIND,len(x)),replace=False);q=x[ids].copy()
        mag=np.exp(rng.uniform(np.log(.0003),np.log(.6),(len(ids),1)))
        if kind=='offset':q+=rng.uniform(-1,1,q.shape)*mag*scale*sensors
        elif kind=='gain':q*=np.exp(rng.uniform(-1,1,q.shape)*mag*sensors)
        elif kind=='noise':q+=rng.normal(size=q.shape)*mag*scale*sensors
        elif kind=='student_noise':q+=rng.standard_t(3,size=q.shape)/np.sqrt(3)*mag*scale*sensors
        elif kind=='sparse':q+=rng.uniform(-1,1,q.shape)*(rng.random(q.shape)<.2)*mag*scale*sensors
        else:
            channel=rng.choice(np.flatnonzero(sensors),len(q));fraction=np.where(rng.random(len(q))<.5,1.,mag[:,0]);rr=np.arange(len(q))
            q[rr,channel]=(1-fraction)*q[rr,channel]+fraction*center[channel]
        queries.append(q);targets.append(y[ids])
    q=np.concatenate(queries);target=np.concatenate(targets);del queries,targets
    strong=analyze(model,q)[-1];q=q[strong];target=target[strong]
    digest=hashlib.sha256();digest.update(memoryview(np.ascontiguousarray(q)).cast('B'));digest.update(memoryview(np.ascontiguousarray(target)).cast('B'))
    raw=reference(model,q,bounded=False);f=np.ascontiguousarray(features(model,q,raw))
    original=model.params['c_recovery_values'];values=original.copy();forest=state['forest'];leaves=leaf_indices(f,forest);cap=state['cap'];bands=np.digitize(raw,state['bins'])
    fitted=np.full(len(q),forest['intercept'])
    for ids in leaves:fitted+=original[ids]
    rate,ridge,passes=.25,1000.,2
    for _ in range(passes):
        for ids in leaves:
            h=np.minimum(raw,cap)+.5*fitted;desired=np.clip(h,0,cap);delta=desired-raw
            weight=model.params['c_recovery_weights'][2*bands+(delta<0).astype(int)]
            unconstrained=raw+weight*delta;pred=np.clip(unconstrained,0,cap)
            derivative=.5*weight*((h>0)&(h<cap)&(unconstrained>0)&(unconstrained<cap))
            counts=np.bincount(ids,weights=derivative**2,minlength=len(values))
            gradient=np.bincount(ids,weights=derivative*(target-pred),minlength=len(values))
            step=rate*(gradient-ridge*(values-original))/(counts+ridge);step[counts==0]=0
            values+=step;fitted+=step[ids]
    model.params[NAME]=values;model.first[NAME]=np.zeros_like(values);model.second[NAME]=np.zeros_like(values)
    state['version']=3
    state['refinement']=dict(seed=SEED,rows=len(q),rows_per_kind=min(ROWS_PER_KIND,len(x)),
        rate=rate,ridge=ridge,passes=passes,gate='source_target_cap',direction='decrease_only',
        loss='final_mixture_squared_error',source_sha256=digest.hexdigest())
    model.meta['parameter_count']=sum(v.size for v in model.params.values());model.validate()
    return dict(state['refinement'])
