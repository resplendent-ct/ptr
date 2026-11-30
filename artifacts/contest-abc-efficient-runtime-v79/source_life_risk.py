"""Small source-fitted life-risk and residual heads, introduced at zero effect.

Only current source inputs and labels fit this branch. No bearing identities,
row IDs, validation data, or sequence context enter its predictions.
"""
import math
import numpy as np
from numeric_runtime import array, triangle_indices

INDICES=[0,1,2,4,14,15,16,17,18,19,21,31,32,33]
SHAPES={'risk_linear':(15,),'risk_qmeans':(2,34),'risk_qrotations':(2,34,34),
        'risk_qscales':(2,34),'risk_qpriors':(2,),'risk_centers':(256,14),'risk_kernel':(256,)}
NAMES=tuple(SHAPES)


def initialize(model,x,y,spec):
    if model.meta.get('source_life_risk'):return
    if model.meta['task']!='regression' or x.shape[1]!=34 or len(y)<512:
        raise ValueError('Life-risk branch requires sufficient B source rows')
    for threshold in (160.,750.):
        if min(np.count_nonzero(y<threshold),np.count_nonzero(y>=threshold))<40:
            raise ValueError('Life-risk branch requires both source risk classes')
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
    from sklearn.cluster import MiniBatchKMeans
    from sklearn.metrics.pairwise import euclidean_distances
    from scipy.linalg import cho_factor,cho_solve
    parent=model.predict(x);raw=np.log(np.maximum(abs(x[:,INDICES]),1e-10))
    sc=StandardScaler().fit(raw);z=sc.transform(raw)
    linear=LogisticRegression(C=.1,max_iter=1000,class_weight='balanced').fit(z,y<750.)
    qraw=np.sign(x)*np.log1p(abs(x));qs=StandardScaler().fit(qraw);q=qs.transform(qraw)
    quadratic=QuadraticDiscriminantAnalysis(reg_param=.1).fit(q,y<160.)
    # Kernel uses the same source spectral representation, clipped as in research.
    kz=np.clip(z,-10,10);seed=int(spec.get('seed',42))
    centers=MiniBatchKMeans(n_clusters=256,random_state=seed,n_init=3,max_iter=100,batch_size=2048).fit(kz).cluster_centers_
    cd=euclidean_distances(centers,centers,squared=True);bandwidth=float(np.median(cd[cd>0])*10.)
    phi=np.exp(-euclidean_distances(kz,centers,squared=True)/bandwidth);kernel=np.exp(-cd/bandwidth)
    target=y-parent;tm=float(target.mean());ts=max(float(target.std()),1.)
    coef=cho_solve(cho_factor(phi.T@phi+.1*kernel+np.eye(256)*1e-6),phi.T@((target-tm)/ts))
    model.meta['source_life_risk']=dict(version=1,steps=0,ramp_epochs=8,fit_rows=len(y),seed=seed,
        indices=INDICES.copy(),mean=sc.mean_.tolist(),scale=sc.scale_.tolist(),qmean=qs.mean_.tolist(),qscale=qs.scale_.tolist(),
        linear_target=float(np.median(y[y<750.])),quadratic_target=float(np.median(y[y<160.])),confidence=.8,
        upper=1000.,width=250.,linear_strength=1.,quadratic_strength=.5,kernel_strength=.25,
        bandwidth=bandwidth,target_mean=tm,target_scale=ts)
    values=[np.r_[linear.coef_[0],linear.intercept_[0]],quadratic.means_,np.asarray(quadratic.rotations_),
            np.asarray(quadratic.scalings_),quadratic.priors_,centers,coef]
    for name,value in zip(NAMES,values):
        model.params[name]=np.asarray(value,dtype=np.float64)
        model.first[name]=np.zeros_like(value,dtype=np.float64);model.second[name]=np.zeros_like(value,dtype=np.float64)
    model.meta['parameter_count']=sum(v.size for v in model.params.values());model.validate()
    a,b,_=heads(model,x[:256])
    np.testing.assert_allclose(a,linear.predict_proba(z[:256])[:,1],rtol=1e-10,atol=1e-12)
    np.testing.assert_allclose(b,quadratic.predict_proba(q[:256])[:,1],rtol=1e-10,atol=1e-12)


def validate(model):
    s=model.meta['source_life_risk']
    fields={'version','steps','ramp_epochs','fit_rows','seed','indices','mean','scale','qmean','qscale','linear_target','quadratic_target','confidence','upper','width','linear_strength','quadratic_strength','kernel_strength','bandwidth','target_mean','target_scale'}
    if not isinstance(s,dict) or set(s)!=fields or s['version']!=1 or s['indices']!=INDICES:
        raise ValueError('Invalid life-risk schema')
    if model.meta['task']!='regression' or len(model.meta.get('raw_paths',model.meta['paths']))!=34:raise ValueError('Life-risk task mismatch')
    for k in ('steps','ramp_epochs','fit_rows','seed'):
        if type(s[k]) is not int or s[k]<0:raise ValueError('Invalid life-risk integer')
    if not 1<=s['ramp_epochs']<=32 or s['fit_rows']<512 or s['seed']>=2**32:raise ValueError('Invalid life-risk architecture')
    for k,n in (('mean',14),('scale',14),('qmean',34),('qscale',34)):
        a=np.asarray(s[k],dtype=float)
        if a.shape!=(n,) or not np.isfinite(a).all() or ('scale' in k and np.any(a<=0)):raise ValueError('Invalid life-risk scaler')
    for k in fields-{'version','steps','ramp_epochs','fit_rows','seed','indices','mean','scale','qmean','qscale'}:
        if type(s[k]) not in (int,float) or not math.isfinite(s[k]):raise ValueError('Invalid life-risk scalar')
    if not (0<=s['linear_target']<750 and 0<=s['quadratic_target']<160 and .5<=s['confidence']<1 and s['upper']==1000. and s['width']==250. and 0<=s['linear_strength']<=1 and 0<=s['quadratic_strength']<=.5 and 0<=s['kernel_strength']<=.25 and s['bandwidth']>0 and s['target_scale']>0):
        raise ValueError('Invalid life-risk bounds')
    if np.any(model.params['risk_qscales']<=0) or np.any(model.params['risk_qpriors']<=0) or not np.isclose(model.params['risk_qpriors'].sum(),1.):raise ValueError('Invalid life-risk probabilities')
    return SHAPES.copy()


def heads(model,x):
    s=model.meta['source_life_risk'];p=model.params
    z=(np.log(np.maximum(abs(x[:,s['indices']]),1e-10))-array(s['mean']))/array(s['scale'])
    logit=z@p['risk_linear'][:14]+p['risk_linear'][14]
    linear=1/(1+np.exp(-np.clip(logit,-700,700)))
    q=(np.sign(x)*np.log1p(abs(x))-array(s['qmean']))/array(s['qscale']);scores=[]
    for i in range(2):
        a=((q-p['risk_qmeans'][i])@p['risk_qrotations'][i])*(p['risk_qscales'][i]**-.5)
        scores.append(-.5*((a*a).sum(1)+np.log(p['risk_qscales'][i]).sum())+np.log(p['risk_qpriors'][i]))
    scores=np.stack(scores,1);prob=np.exp(scores-scores.max(1,keepdims=True));quadratic=prob[:,1]/prob.sum(1)
    z=np.clip(z,-10,10);centers=p['risk_centers'];residual=np.empty(len(x))
    for start in range(0,len(x),1024):
        q=z[start:start+1024];distance=np.maximum(0,(q*q).sum(1)[:,None]+(centers*centers).sum(1)[None,:]-2*q@centers.T)
        residual[start:start+1024]=np.exp(-distance/s['bandwidth'])@p['risk_kernel']*s['target_scale']+s['target_mean']
    return linear,quadratic,residual


def mixture(base,linear,quadratic,residual,state):
    fraction=min(1.,state['steps']/state['ramp_epochs']);coordinate=(state['upper']-base)/state['width'];gate=np.clip(coordinate,0,1)
    dg=-((coordinate>0)&(coordinate<1)).astype(float)/state['width'];value=base.copy();derivative=np.ones_like(base)
    for prob,target,strength in ((linear,state['linear_target'],state['linear_strength']),(quadratic,state['quadratic_target'],state['quadratic_strength'])):
        risk=np.clip((prob-state['confidence'])/(1-state['confidence']),0,1);delta=np.maximum(base-target,0)
        a=fraction*strength*risk;value-=a*gate*delta;derivative-=a*(dg*delta+gate*(base>target))
    value+=fraction*state['kernel_strength']*residual
    return np.maximum(0,value),derivative*(value>0)


def combine(model,x,base):
    s=model.meta['source_life_risk']
    if not s['steps']:return base
    return mixture(base,*heads(model,x),s)[0]


def advance(model):model.meta['source_life_risk']['steps']+=1
