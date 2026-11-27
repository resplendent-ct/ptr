"""Source-only, sparse-corruption trained C residual forest.

This replaces the two old compensation forests. The inherited backbone still
learns through a differentiable convex mixture; its first prediction is unchanged.
Only numeric inputs and fixed source geometry enter prediction. Quantization is
used to generate training corruptions, never as an inference decision rule.
"""
import math
import numpy as np
import source_quantile_trees as trees
from numeric_runtime import array

NAMES=('c_native_values',)


def strength(model):
    s=model.meta['source_robust_native'];age=model.meta['source_support_guard']['steps']-s['start_steps']
    return s['maximum']*min(1.,max(0.,age/s['ramp_epochs']))


def features(model,x,raw,info=None):
    from source_baseline_recovery import features as recovery_features,analyze
    if info is None:info=analyze(model,x)
    labels,z=info[:2];precision=array(model.meta['source_support_guard']['precision']);residual=np.empty_like(z)
    for k in np.unique(labels):
        keep=labels==k;residual[keep]=(z[keep]@precision[k])/np.sqrt(np.diag(precision[k]))
    return np.c_[recovery_features(model,x,raw,info[:3]),np.sign(residual)*np.log1p(abs(residual))]


def forecast(model,x,raw=None):
    from source_support_guard import reference
    if raw is None:raw=reference(model,x,bounded=False)
    s=model.meta['source_robust_native']
    return np.maximum(0.,raw+trees.predict_values(features(model,x,raw),s['forest'],model.params['c_native_values']))


def mixture(model,base,fixed):
    a=strength(model)
    if not a:return base
    return (1.-a)*np.maximum(0.,base)+a*fixed


def combine(model,x,base):
    return mixture(model,base,forecast(model,x)) if strength(model) else base


def validate(model):
    s=model.meta['source_robust_native']
    fields={'version','forest','start_steps','ramp_epochs','maximum','fit_rows','augmented_rows','fit_seed','views','trees','leaves','source_resolution','variable_sensors','source_cap_rows','augmentation_cap_rows'}
    if not isinstance(s,dict) or set(s)!=fields or s['version']!=1 or not model.meta.get('source_baseline_recovery') or model.meta.get('source_compensation'):
        raise ValueError('Invalid robust native schema')
    if model.meta.get('feature_transform')!='condition_sensors':raise ValueError('Robust native requires conditional C backbone')
    for k in ('start_steps','ramp_epochs','fit_rows','augmented_rows','fit_seed','views','trees','leaves','source_cap_rows','augmentation_cap_rows'):
        if type(s[k]) is not int or s[k]<0:raise ValueError('Invalid robust native fit metadata')
    if not 1<=s['ramp_epochs']<=64 or s['start_steps']>model.meta['source_support_guard']['steps'] or s['fit_rows']<192 or not 1<=s['views']<=512 or not 1<=s['trees']<=512 or not 2<=s['leaves']<=31 or not 1<=s['fit_seed']<2**32:
        raise ValueError('Invalid robust native fit bounds')
    if type(s['maximum']) not in (int,float) or not math.isfinite(s['maximum']) or not 0<s['maximum']<=.9:raise ValueError('Invalid robust native mixture')
    resolution=np.asarray(s['source_resolution']);sensors=s['variable_sensors']
    if resolution.shape!=(21,) or not np.isfinite(resolution).all() or np.any(resolution<0) or not isinstance(sensors,list) or sensors!=sorted(set(sensors)) or any(type(j) is not int or not 0<=j<21 for j in sensors):raise ValueError('Invalid source corruption geometry')
    forest=s['forest']
    if not isinstance(forest,dict) or set(forest)!={'roots','nodes','intercept'} or len(forest['roots'])!=s['trees']:raise ValueError('Invalid robust native forest')
    checked=dict(forest,version=1,steps=0,ramp_epochs=8,maximum=.5,strength=0.,quantile=.5,fit_rows=s['fit_rows']+s['augmented_rows'],fit_seed=s['fit_seed'],optimizer='source_histogram_quantile_v1')
    n=trees.validate(checked,74,model.params['c_native_values'],max_nodes=s['trees']*(2*s['leaves']-1))
    return dict(c_native_values=(n,))


def initialize(model,x,y,spec=None):
    if model.meta.get('source_robust_native'):return
    if model.meta.get('source_compensation'):raise ValueError('Robust native and legacy compensation are exclusive')
    from source_baseline_recovery import analyze
    from source_support_guard import reference
    from sklearn.ensemble import HistGradientBoostingRegressor
    spec={} if spec is None else spec
    seed=spec.get('seed',462101);views=spec.get('views',256);count=spec.get('trees',512);leaves=spec.get('leaves',31)
    rng=np.random.default_rng(seed);vi=np.asarray(model.meta['source_support_guard']['condition']['sensor_indices']);constant=np.asarray(model.meta['source_baseline_recovery']['constant_mask'],bool)
    variable=np.flatnonzero(np.all(~constant,axis=0));resolution=np.zeros(21)
    for j,col in enumerate(vi):
        if len(np.unique(x[:,col]))<32:continue
        for digits in range(5):
            step=10.**(-digits);q=x[:,col]/step
            if np.max(abs(q-np.rint(q)))<1e-6:resolution[j]=step;break
    n=min(spec.get('source_cap_rows',100000),len(x));ix=rng.choice(len(x),n,replace=False);raw=reference(model,x[ix],bounded=False)
    source_x=features(model,x[ix],raw);source_y=y[ix]-raw;aug_x=[];aug_y=[];scale=x.std(0);center=x.mean(0)
    for view in range(views):
        if not len(variable):break
        ix=rng.choice(len(x),min(1024,len(x)),replace=False);q=x[ix].copy();channels=vi[rng.choice(variable,int(rng.integers(1,min(5,len(variable))+1)),replace=False)]
        magnitude=float(np.exp(rng.uniform(np.log(.0003),np.log(.05))));kind=view%10
        if kind<7:q[:,channels]+=rng.uniform(-magnitude,magnitude,len(channels))*scale[channels]
        elif kind==7:q[:,channels]*=np.exp(rng.uniform(-magnitude,magnitude,len(channels)))
        elif kind==8:q[:,channels]+=rng.normal(size=(len(q),len(channels)))*magnitude*scale[channels]
        else:q[:,channels]=(1-magnitude)*q[:,channels]+magnitude*center[channels]
        if view%2:
            rounded=resolution>0;q[:,vi[rounded]]=np.rint(q[:,vi[rounded]]/resolution[rounded])*resolution[rounded]
        info=analyze(model,q);keep=~info[-1]
        if np.any(keep):
            q=q[keep];raw=reference(model,q,bounded=False);aug_x.append(features(model,q,raw,tuple(a[keep] for a in info)));aug_y.append(y[ix][keep]-raw)
    if aug_x:
        ax=np.concatenate(aug_x);ay=np.concatenate(aug_y);n_aug=min(len(ax),spec.get('augmentation_cap_rows',100000));ix=rng.choice(len(ax),n_aug,replace=False);fx=np.r_[source_x,ax[ix]];fy=np.r_[source_y,ay[ix]]
    else:n_aug=0;fx=source_x;fy=source_y
    estimator=HistGradientBoostingRegressor(loss='squared_error',max_iter=count,max_leaf_nodes=leaves,min_samples_leaf=128,l2_regularization=20,max_features=.75,early_stopping=False,learning_rate=.07,random_state=seed).fit(fx,fy)
    forest,values=trees.export(estimator)
    model.meta['source_robust_native']=dict(version=1,forest=forest,start_steps=model.meta['source_support_guard']['steps'],ramp_epochs=8,maximum=spec.get('maximum',.65),fit_rows=len(x),augmented_rows=n_aug,fit_seed=seed,views=views,trees=count,leaves=leaves,source_resolution=resolution.tolist(),variable_sensors=variable.tolist(),source_cap_rows=len(source_x),augmentation_cap_rows=spec.get('augmentation_cap_rows',100000))
    model.params['c_native_values']=values;model.first['c_native_values']=np.zeros_like(values);model.second['c_native_values']=np.zeros_like(values);model.meta['parameter_count']=sum(v.size for v in model.params.values());model.validate()
    if not np.allclose(trees.predict_values(fx[:2048],forest,values),estimator.predict(fx[:2048]),rtol=1e-12,atol=1e-10):raise ValueError('Portable robust native forest differs')
