"""Source-only conditional Gaussian prior; constant sensors are implicit zeros.

The compact representation omits only deterministic source-constant coordinates.
No source rows, labels, identifiers or request outputs are retained.
"""
import hashlib
import numpy as np
from numeric_runtime import array


def initialize(model,x):
    if model.meta.get('c_noise_prior'):return
    if model.meta.get('input_alignment'):raise ValueError('Prior requires the initial source stage')
    from sklearn.cluster import KMeans
    from threadpoolctl import threadpool_limits
    from condition_calibration import labels as condition_labels
    c=model.meta['source_support_guard']['condition'];vi=c['sensor_indices'];labels=condition_labels(x,c);mean=array(c['sensor_mean']);scale=np.maximum(x[:,vi].std(0),1e-7);z=(x[:,vi]-mean[labels])/scale
    constant=array(model.meta['source_baseline_recovery']['constant_mask'],dtype=bool);groups=[];iterations=[]
    for k in range(6):
        active=np.flatnonzero(~constant[k]);a=z[labels==k][:,active]
        if len(a)<256 or not len(active):raise ValueError('Insufficient source prior coverage')
        norm=np.maximum(a.std(0),1e-5)
        with threadpool_limits(limits=1):fit=KMeans(n_clusters=16,n_init=2,random_state=670111).fit(a/norm)
        centers=np.array([a[fit.labels_==j].mean(0) for j in range(16)]);weights=np.bincount(fit.labels_,minlength=16)/len(a);residual=a-centers[fit.labels_];cov=residual.T@residual/len(a)
        groups.append(dict(active=active.tolist(),centers=centers.tolist(),weights=weights.tolist(),covariance=cov.tolist()));iterations.append(int(fit.n_iter_))
    model.meta['c_noise_prior']=dict(version=1,groups=groups,scale=scale.tolist(),seed=670111,rows=len(x),iterations=iterations,source_sha256=hashlib.sha256(np.asarray(x,dtype='<f8').tobytes()).hexdigest())
    model.validate()


def validate(model):
    if not model.meta.get('source_baseline_recovery'):raise ValueError('Missing prior source geometry')
    s=model.meta['c_noise_prior'];fields={'version','groups','scale','seed','rows','iterations','source_sha256'}
    if set(s)!=fields or s['version']!=1 or s['seed']!=670111 or type(s['rows']) is not int or s['rows']<1536:raise ValueError('Invalid C prior schema')
    scale=np.asarray(s['scale']);constant=np.asarray(model.meta['source_baseline_recovery']['constant_mask'],bool)
    if scale.shape!=(21,) or not np.isfinite(scale).all() or np.any(scale<1e-7) or len(s['groups'])!=6:raise ValueError('Invalid C prior scale')
    if len(s['iterations'])!=6 or any(type(i) is not int or not 1<=i<=300 for i in s['iterations']):raise ValueError('Invalid prior fit counts')
    digest=s['source_sha256']
    if not isinstance(digest,str) or len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest):raise ValueError('Invalid C prior provenance')
    for k,g in enumerate(s['groups']):
        if set(g)!={'active','centers','weights','covariance'} or any(type(i) is not int for i in g['active']) or g['active']!=np.flatnonzero(~constant[k]).tolist():raise ValueError('Invalid C prior coordinates')
        d=len(g['active']);centers=np.asarray(g['centers']);weights=np.asarray(g['weights']);cov=np.asarray(g['covariance'])
        if centers.shape!=(16,d) or weights.shape!=(16,) or cov.shape!=(d,d) or not all(np.isfinite(v).all() for v in (centers,weights,cov)):raise ValueError('Invalid C prior geometry')
        if np.any(weights<=0) or not np.isclose(weights.sum(),1.,atol=1e-10) or not np.allclose(cov,cov.T,rtol=0,atol=1e-10) or np.linalg.eigvalsh(cov).min()<-1e-10:raise ValueError('Invalid C prior covariance')


def precision(group,tau):
    from numeric_runtime import _CACHE,_remember
    source=group['covariance'];key=('c_noise_prior_precision',id(source),float(tau));found=_CACHE.get(key)
    if found is not None:
        _CACHE.move_to_end(key);return found[1]
    value=np.linalg.inv(array(source)+tau*tau*np.eye(len(source)));value.flags.writeable=False
    return _remember(key,(source,),value,value.nbytes)


def restore(model,x,tau):
    from condition_calibration import labels as condition_labels
    s=model.meta['c_noise_prior'];c=model.meta['source_support_guard']['condition'];vi=c['sensor_indices'];labels=condition_labels(x,c);mean=array(c['sensor_mean']);scale=array(s['scale']);z=(x[:,vi]-mean[labels])/scale
    constant=array(model.meta['source_baseline_recovery']['constant_mask'],dtype=bool);out=np.zeros_like(z);distance=np.zeros(len(x))
    for k in np.unique(labels):
        ix=np.flatnonzero(labels==k);g=s['groups'][int(k)];active=g['active'];a=z[ix][:,active];delta=a[:,None]-array(g['centers'])[None];projected=delta@precision(g,tau);dist=np.sum(delta*projected,2);logw=-.5*dist+np.log(array(g['weights']));logw-=logw.max(1)[:,None];w=np.exp(logw);w/=w.sum(1)[:,None]
        out[np.ix_(ix,active)]=a-tau*tau*np.sum(w[:,:,None]*projected,1);distance[ix]=dist.min(1)+np.sum(z[ix][:,constant[k]]**2,1)/(tau*tau)
    fixed=x.copy();fixed[:,vi]=out*scale+mean[labels];return fixed,distance


def expectation(model,x,tau,reference,count=4):
    """Average predictions at the four strongest posterior component means.

    The source GMM is fixed. Each query has its own mixture weights, so query
    batching/order cannot change the function. No sampling or new state is used.
    """
    from condition_calibration import labels as condition_labels
    if count!=4:raise ValueError('Unsupported posterior quadrature size')
    s=model.meta['c_noise_prior'];c=model.meta['source_support_guard']['condition'];vi=c['sensor_indices']
    labels=condition_labels(x,c);mean=array(c['sensor_mean']);scale=array(s['scale']);z=(x[:,vi]-mean[labels])/scale
    result=np.empty(len(x))
    for k in np.unique(labels):
        ix=np.flatnonzero(labels==k);g=s['groups'][int(k)];active=g['active'];a=z[ix][:,active]
        delta=a[:,None]-array(g['centers'])[None];projected=delta@precision(g,tau)
        logw=-.5*np.sum(delta*projected,2)+np.log(array(g['weights']))
        order=np.argsort(logw,axis=1,kind='stable')[:,-count:];weights=np.take_along_axis(logw,order,axis=1)
        weights-=weights.max(1)[:,None];weights=np.exp(weights);weights/=weights.sum(1)[:,None]
        total=np.zeros(len(ix))
        for j in range(count):
            restored=np.zeros((len(ix),21));restored[:,active]=a-tau*tau*projected[np.arange(len(ix)),order[:,j]]
            fixed=x[ix].copy();fixed[:,vi]=restored*scale+mean[k]
            total+=weights[:,j]*reference.predict(fixed)
        result[ix]=total
    return result
