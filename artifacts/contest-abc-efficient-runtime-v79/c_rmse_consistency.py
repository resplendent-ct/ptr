"""Pointwise C consistency correction, trained on source inputs only.

The frozen trust weights were selected by training-only per-scenario MSE
constraints. Serving never reads row identities, batch statistics or labels.
"""
import numpy as np
from numeric_runtime import array
import source_quantile_trees as trees
NAMES=('c_rmse_values','c_rmse_weights')
WEIGHTS=(.5919162274438218,.0028653060666093363,.2368874765919325,.99,.050194990569232205,.18986057865428663,.4342265889935451,.07658631314259684,.99,.1197665173767344,0.,.009194178749590904,0.,.09691330539152332)
QUANTILES=(.1,.25,.5,.75,.9,.95)

def active(model,x,analysis=None):
    if analysis is not None and len(analysis)>=5 and not np.any(analysis[-1]):return np.zeros(len(x),dtype=bool)
    from source_baseline_recovery import analyze
    labels=(analyze(model,x) if analysis is None else analysis)[0];s=model.meta['source_baseline_recovery'];vi=model.meta['source_support_guard']['condition']['sensor_indices'];constant=array(s['constant_mask'],dtype=bool)[labels]
    invalid=constant&((x[:,vi]<array(s['lower'])[labels]-array(s['padding']))|(x[:,vi]>array(s['upper'])[labels]+array(s['padding'])))
    return invalid.sum(1)>constant.sum(1)/2

def combine(model,x,base,analysis=None):
    use=active(model,x,analysis=analysis)
    if not np.any(use):return base
    from source_baseline_recovery import features
    s=model.meta['c_rmse_consistency'];p=base[use];f=features(model,x[use],p)
    d=np.clip(trees.predict_values(f,s['forest'],model.params['c_rmse_values']),-30,30)
    ix=2*np.digitize(p,array(s['bins']))+(d<0)
    out=base.copy();out[use]=np.maximum(0,p+d*model.params['c_rmse_weights'][ix]);return out

def transform(x,source,model,seed,magnitude,kind):
    rng=np.random.default_rng(seed);q=x.copy();mask=np.zeros(x.shape[1]);mask[model.meta['source_support_guard']['condition']['sensor_indices']]=1;scale=source.std(0)
    if kind=='gain':q*=np.exp(rng.uniform(-1,1,q.shape)*magnitude*mask)
    elif kind in ('noise','student'):
        noise=rng.normal(size=q.shape) if kind=='noise' else rng.standard_t(3,size=q.shape)/np.sqrt(3)
        q+=noise*magnitude*scale*mask
    elif kind=='drop':
        j=rng.choice(np.flatnonzero(mask),len(q));q[np.arange(len(q)),j]=source.mean(0)[j]
    elif kind!='clean':
        offset=rng.uniform(-1,1,q.shape)*magnitude*scale*mask
        if kind=='sparse':offset*=rng.random(q.shape)<.2
        q+=offset
    return q

def initialize(model,x):
    if model.meta.get('c_rmse_consistency'):return
    if model.meta.get('input_alignment'):raise ValueError('Consistency requires unaligned source model')
    from sklearn.ensemble import HistGradientBoostingRegressor
    from source_baseline_recovery import features
    from threadpoolctl import threadpool_limits
    rng=np.random.default_rng(550201);fx=[];targets=[];weights=[]
    for i,kind in enumerate(('clean','gain','offset','noise','sparse','student','drop')):
        ix=rng.choice(len(x),min(6000,len(x)),replace=False);raw=x[ix];mag=np.exp(rng.uniform(np.log(.002),np.log(.6),(len(ix),1)))
        q=transform(raw,x,model,550201+i,mag,kind);clean=model.predict(raw);pred=model.predict(q)
        fx.append(features(model,q,pred));targets.append(np.zeros(len(ix)) if kind=='clean' else clean-pred);weights.append(np.full(len(ix),6. if kind=='clean' else 1.))
    f=np.concatenate(fx);y=np.concatenate(targets)
    with threadpool_limits(limits=1):
        est=HistGradientBoostingRegressor(loss='absolute_error',max_iter=96,max_leaf_nodes=15,learning_rate=.05,min_samples_leaf=80,l2_regularization=50.,early_stopping=False,random_state=550201).fit(f,y,sample_weight=np.concatenate(weights))
    forest,values=trees.export(est)
    ids=np.random.default_rng(550701).choice(len(x),min(4096,len(x)),replace=False)
    bins=np.quantile(model.predict(x[ids]),QUANTILES)
    if not np.allclose(trees.predict_values(f[:2048],forest,values),est.predict(f[:2048]),rtol=1e-10,atol=1e-9):raise ValueError('Consistency forest export differs')
    model.meta['c_rmse_consistency']=dict(version=1,forest=forest,bins=bins.tolist(),fit_rows=len(x),augmentation_rows=len(y),seed=550201,calibration='source_mse_margin2_8seeds',gate='majority_constant_invalid')
    for name,value in zip(NAMES,(values,np.asarray(WEIGHTS))):
        model.params[name]=value;model.first[name]=np.zeros_like(value);model.second[name]=np.zeros_like(value)
    model.meta['parameter_count']=sum(v.size for v in model.params.values());model.validate()

def validate(model):
    s=model.meta['c_rmse_consistency']
    if set(s)!={'version','forest','bins','fit_rows','augmentation_rows','seed','calibration','gate'} or s['version']!=1 or s['seed']!=550201 or s['calibration']!='source_mse_margin2_8seeds' or s['gate']!='majority_constant_invalid':raise ValueError('Invalid consistency state')
    if not model.meta.get('source_baseline_recovery') or any(type(s[k]) is not int or s[k]<=0 for k in ('fit_rows','augmentation_rows')):raise ValueError('Invalid consistency fit record')
    b=np.asarray(s['bins']);w=model.params['c_rmse_weights']
    if b.shape!=(6,) or not np.isfinite(b).all() or np.any(np.diff(b)<0) or not np.array_equal(w,WEIGHTS):raise ValueError('Invalid consistency calibration')
    forest=s['forest']
    if set(forest)!={'roots','nodes','intercept'} or len(forest['roots'])!=96:raise ValueError('Invalid consistency forest')
    checked=dict(forest,version=1,steps=0,ramp_epochs=8,maximum=.5,strength=0.,quantile=.5,fit_rows=s['augmentation_rows'],fit_seed=s['seed'],optimizer='source_histogram_quantile_v1')
    from c_fast_validate import validate as vf
    n=vf(checked,53,model.params['c_rmse_values'],max_nodes=2784)
    return dict(c_rmse_values=(n,),c_rmse_weights=(14,))


# Selected on public development scenarios, then fixed before fresh-seed checks.
# These are mixture hyperparameters; existing source geometry determines trust.
def initialize_baseline_floor(model):
    if model.meta.get('c_baseline_floor'):return
    if not model.meta.get('source_baseline_recovery'):raise ValueError('Missing baseline geometry')
    model.meta['c_baseline_floor']=dict(version=1,scale=.01,power=4,floor=.1)
    validate_baseline_floor(model)


def validate_baseline_floor(model):
    state=model.meta['c_baseline_floor']
    if (state!={'version':1,'scale':.01,'power':4,'floor':.1}
            or not model.meta.get('source_baseline_recovery')):
        raise ValueError('Invalid baseline-floor configuration')


def baseline_floor(model,x,value,analysis=None):
    state=model.meta.get('c_baseline_floor')
    if state is None:return value
    use=active(model,x,analysis=analysis)
    if not np.any(use):return value
    from source_support_guard import reference
    from condition_calibration import labels as condition_labels
    x=np.asarray(x);c=model.meta['source_support_guard']['condition']
    ix=np.flatnonzero(use);q=x[ix];label=condition_labels(q,c)
    mean=array(c['sensor_mean'])[label]
    constant=array(model.meta['source_baseline_recovery']['constant_mask'],dtype=bool)[label]
    observed=constant&(np.abs(mean)>1e-6)
    relative=np.abs(q[:,c['sensor_indices']]-mean)/np.maximum(np.abs(mean),1.)
    energy=np.sqrt(np.sum(relative**2*observed,axis=1)/np.maximum(observed.sum(1),1))
    amount=state['floor']+(1-state['floor'])*np.minimum(1.,(energy/state['scale'])**state['power'])
    raw=reference(model,q,bounded=False);out=value.copy()
    out[ix]=raw+amount*(value[ix]-raw)
    return out
