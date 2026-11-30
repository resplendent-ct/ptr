"""Source-only C residual recovery with an immutable original-baseline anchor.

The small mixture is calibrated offline on source-training stress views with
per-scenario original-baseline constraints and a sampling-uncertainty margin.
It is frozen before confirmation, copied into checkpoint tensors and counted
as model parameters. The residual forest is fitted on the current public
training inputs during initialization. Inference uses one numeric query only.
"""
import math
import numpy as np
from numeric_runtime import array
import source_quantile_trees as trees

NAMES=('c_recovery_values','c_recovery_weights')
SOURCE_MIXTURE=(
    .5812231510681111,.2174966024777724,.131141810321203,.9999999999999999,
    .11237976881123242,.13078799774159583,.5764294355025572,.02367061745018307,
    .07396746409261581,.05867916318029678,.31777585201070047,.08669363844007892,
    0.,.3389777133524381,0.,1.,0.,1.)
QUANTILES=(.05,.25,.5,.75,.9,.95,.99,1.)


def strength(model):
    return min(1.,max(0.,(model.meta['source_support_guard']['steps']-model.meta['source_baseline_recovery']['start_steps'])/8.))


def analyze(model,x):
    from source_support_guard import analyze as support_analysis
    labels,z,distance,outside=support_analysis(model,x)
    s=model.meta['source_baseline_recovery'];vi=model.meta['source_support_guard']['condition']['sensor_indices']
    invalid=np.any(np.asarray(s['constant_mask'],dtype=bool)[labels]&
        ((x[:,vi]<array(s['lower'])[labels]-array(s['padding']))|
         (x[:,vi]>array(s['upper'])[labels]+array(s['padding']))),axis=1)
    strong=invalid|(distance>2.*array(s['max_distance'])[labels])
    return labels,z,distance,outside,strong


def strong_from_analysis(model,x,labels,distance):
    s=model.meta['source_baseline_recovery'];vi=model.meta['source_support_guard']['condition']['sensor_indices']
    return np.any(np.asarray(s['constant_mask'],dtype=bool)[labels]&
        ((x[:,vi]<array(s['lower'])[labels]-array(s['padding']))|
         (x[:,vi]>array(s['upper'])[labels]+array(s['padding']))),axis=1)|(distance>2.*array(s['max_distance'])[labels])


def features(model,x,raw,analysis=None):
    labels,z,distance=analyze(model,x)[:3] if analysis is None else analysis[:3]
    normalized=np.clip((x-model.params['c_support_mean'])/model.params['c_support_scale'],-10,10)
    out=np.c_[np.sign(z)*np.log1p(abs(z)),normalized,np.eye(6)[labels],raw,np.log1p(distance)]
    digits=model.meta['source_baseline_recovery'].get('feature_round_digits')
    return np.round(out,digits) if digits is not None else out


def fixed_target(model,x,raw):
    info=analyze(model,x);strong=info[-1];target=raw.copy()
    if np.any(strong):
        s=model.meta['source_baseline_recovery'];ids=np.flatnonzero(strong)
        f=features(model,x[ids],raw[ids],tuple(a[ids] for a in info[:3]))
        from c_fast_predict import forest_predict
        residual=forest_predict(model,f,'rec')
        if residual is None:residual=trees.predict_values(f,s['forest'],model.params['c_recovery_values'])
        desired=np.maximum(0.,np.minimum(np.minimum(raw[ids],s['cap'])+.5*residual,s['cap']))
        delta=desired-raw[ids];bands=np.digitize(raw[ids],array(s['bins']))
        weight=model.params['c_recovery_weights'][2*bands+(delta<0).astype(int)]
        target[ids]=np.maximum(0.,np.minimum(raw[ids]+weight*delta,s['cap']))
        if s.get('refinement'):
            high=raw[ids]>=s['cap']
            if np.any(high):
                refined=forest_predict(model,f[high],'refined')
                if refined is None:refined=trees.predict_values(f[high],s['forest'],model.params['c_recovery_refined_values'])
                rv=raw[ids[high]];change=np.clip(np.minimum(rv,s['cap'])+.5*refined,0.,s['cap'])-rv
                w=model.params['c_recovery_weights'][2*bands[high]+(change<0).astype(int)]
                target[ids[high]]=np.minimum(target[ids[high]],np.clip(rv+w*change,0.,s['cap']))
    return target,strong


def validate(model):
    s=model.meta['source_baseline_recovery']
    fields={'version','lower','upper','constant_mask','padding','max_distance','bins','cap','forest','fit_rows','augmentation_rows','fit_seed','calibration','start_steps'}
    extra=({'feature_round_digits'} if s.get('version') in (2,3) else set())|({'refinement'} if s.get('version')==3 else set())
    if not isinstance(s,dict) or set(s)!=fields|extra or s['version'] not in (1,2,3) or s['calibration']!='source_constrained_margin2_v1' or not model.meta.get('source_support_guard'):
        raise ValueError('Invalid original-baseline recovery schema')
    if s['version'] in (2,3) and s['feature_round_digits']!=9:raise ValueError('Invalid portable feature precision')
    for key,shape in [('lower',(6,21)),('upper',(6,21)),('padding',(21,)),('max_distance',(6,)),('bins',(8,))]:
        a=np.asarray(s[key]);
        if a.shape!=shape or not np.isfinite(a).all():raise ValueError('Invalid recovery geometry')
    mask=np.asarray(s['constant_mask'])
    if mask.shape!=(6,21) or mask.dtype!=np.bool_ or np.any(np.asarray(s['lower'])>s['upper']) or np.any(np.asarray(s['padding'])<=0) or np.any(np.asarray(s['max_distance'])<=0) or np.any(np.diff(s['bins'])<0):
        raise ValueError('Invalid recovery support limits')
    if type(s['cap']) not in (int,float) or not math.isfinite(s['cap']) or s['cap']<=0 or s['cap']!=model.meta['source_support_guard']['cap']:
        raise ValueError('Invalid recovery cap')
    if any(type(s[k]) is not int or s[k]<=0 for k in ['fit_rows','augmentation_rows','fit_seed']) or s['fit_seed']!=461209:
        raise ValueError('Invalid recovery fit metadata')
    if type(s['start_steps']) is not int or not 0<=s['start_steps']<=model.meta['source_support_guard']['steps']:raise ValueError('Invalid recovery introduction age')
    forest=s['forest']
    if not isinstance(forest,dict) or set(forest)!={'roots','nodes','intercept'} or len(forest['roots'])!=64:
        raise ValueError('Invalid recovery forest')
    checked=dict(forest,version=1,steps=0,ramp_epochs=8,maximum=.5,strength=0.,quantile=.5,fit_rows=s['augmentation_rows'],fit_seed=s['fit_seed'],optimizer='source_histogram_quantile_v1')
    from c_fast_validate import validate as validate_forest
    count=validate_forest(checked,53,model.params['c_recovery_values'],max_nodes=1856)
    weights=model.params['c_recovery_weights']
    if weights.shape!=(18,) or not np.isfinite(weights).all() or np.any(weights<0) or np.any(weights>1):raise ValueError('Invalid constrained recovery mixture')
    shapes=dict(c_recovery_values=(count,),c_recovery_weights=(18,))
    if s['version']==3:
        r=s['refinement']
        if not isinstance(r,dict) or set(r)!={'seed','rows','rows_per_kind','rate','ridge','passes','gate','direction','loss','source_sha256'}:raise ValueError('Invalid recovery refinement schema')
        if any(type(r[k]) is not int for k in ('seed','rows','rows_per_kind','passes')) or r['seed']!=500201 or not 0<=r['rows']<=6*r['rows_per_kind'] or not 1<=r['rows_per_kind']<=min(12000,s['fit_rows']) or r['passes']!=2:raise ValueError('Invalid recovery refinement dimensions')
        if r['rate']!=.25 or r['ridge']!=1000. or r['gate']!='source_target_cap' or r['direction']!='decrease_only' or r['loss']!='final_mixture_squared_error':raise ValueError('Invalid recovery refinement objective')
        if not isinstance(r['source_sha256'],str) or len(r['source_sha256'])!=64 or any(c not in '0123456789abcdef' for c in r['source_sha256']):raise ValueError('Invalid recovery source digest')
        shapes['c_recovery_refined_values']=(count,)
    return shapes


def initialize(model,x,y):
    if model.meta.get('source_baseline_recovery'):return
    from source_support_guard import analyze as support_analysis,reference
    from sklearn.ensemble import HistGradientBoostingRegressor
    labels,_,distance,_=support_analysis(model,x);vi=model.meta['source_support_guard']['condition']['sensor_indices']
    lower=np.array([x[labels==k][:,vi].min(0) for k in range(6)])
    upper=np.array([x[labels==k][:,vi].max(0) for k in range(6)])
    global_scale=x[:,vi].std(0)
    s=dict(version=2,feature_round_digits=9,lower=lower.tolist(),upper=upper.tolist(),
        constant_mask=((upper-lower)<=np.maximum(global_scale*1e-4,1e-7)).tolist(),
        padding=np.maximum(global_scale*1e-8,1e-7).tolist(),
        max_distance=[float(distance[labels==k].max()) for k in range(6)],
        bins=np.quantile(y,QUANTILES).tolist(),cap=model.meta['source_support_guard']['cap'],
        fit_rows=len(y),augmentation_rows=0,fit_seed=461209,calibration='source_constrained_margin2_v1',start_steps=model.meta['source_support_guard']['steps'])
    model.meta['source_baseline_recovery']=s
    rng=np.random.default_rng(s['fit_seed']);fx=[];fy=[];scale=x.std(0);center=x.mean(0)
    sensor_mask=np.zeros(x.shape[1],dtype=bool);sensor_mask[vi]=True
    for kind in ['clean','offset','gain','noise','sparse','student_noise','drop_sensor']:
        ix=rng.choice(len(x),min(24000,len(x)),replace=False);q=x[ix].copy()
        magnitude=np.exp(rng.uniform(np.log(.0003),np.log(.3),(len(ix),1)))
        if kind=='offset':q+=rng.uniform(-1,1,q.shape)*magnitude*scale*sensor_mask
        elif kind=='gain':q*=np.exp(rng.uniform(-1,1,q.shape)*magnitude*sensor_mask)
        elif kind=='noise':q+=rng.normal(size=q.shape)*magnitude*scale*sensor_mask
        elif kind=='student_noise':q+=rng.standard_t(3,size=q.shape)/np.sqrt(3)*magnitude*scale*sensor_mask
        elif kind=='sparse':q+=rng.uniform(-1,1,q.shape)*(rng.random(q.shape)<.2)*magnitude*scale*sensor_mask
        elif kind=='drop_sensor':
            channel=rng.choice(np.flatnonzero(sensor_mask),len(q));fraction=np.where(rng.random(len(q))<.5,1.,magnitude[:,0]);rows=np.arange(len(q))
            q[rows,channel]=(1-fraction)*q[rows,channel]+fraction*center[channel]
        raw=reference(model,q,bounded=False)
        fx.append(features(model,q,raw));fy.append(y[ix]-np.minimum(raw,s['cap']))
    fx=np.concatenate(fx);fy=np.concatenate(fy);s['augmentation_rows']=len(fy)
    from threadpoolctl import threadpool_limits
    from c_histogram_sharing import shared_histograms
    with threadpool_limits(limits=1,user_api='openmp'),shared_histograms():
        estimator=HistGradientBoostingRegressor(loss='squared_error',max_iter=64,max_leaf_nodes=15,min_samples_leaf=64,l2_regularization=1.,learning_rate=.1,early_stopping=False,random_state=s['fit_seed']).fit(fx,fy)
    forest,values=trees.export(estimator);s['forest']=forest
    for key,value in zip(NAMES,[values,np.asarray(SOURCE_MIXTURE,dtype=np.float64)]):
        model.params[key]=value;model.first[key]=np.zeros_like(value);model.second[key]=np.zeros_like(value)
    model.meta['parameter_count']=sum(v.size for v in model.params.values());model.validate()
    probe=trees.predict_values(fx[:2048],forest,values)
    if not np.allclose(probe,estimator.predict(fx[:2048]),rtol=1e-12,atol=1e-10):raise ValueError('Portable recovery forest differs')
