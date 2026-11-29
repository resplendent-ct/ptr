"""B source-fitted Gaussian denoising with current-source noise estimation.

Fit a compact source prior before drift. Fit noise variance from current TRAIN
likelihood; public validation selects bounded strengths and the existing short
reference grid. Every serving decision uses only the current numeric query.
"""
import copy,time,hashlib
import numpy as np
from numeric_runtime import array

def initialize(model,x):
    if model.meta.get('source_denoising'):return
    from sklearn.cluster import KMeans
    from threadpoolctl import threadpool_limits
    mean=x.mean(0);scale=np.maximum(x.std(0),1e-8);z=(x-mean)/scale
    with threadpool_limits(limits=1):fit=KMeans(n_clusters=16,n_init=3,random_state=620701).fit(z)
    centers=[];variance=[];weights=[]
    for k in range(16):
        q=z[fit.labels_==k];centers.append(q.mean(0));variance.append(np.maximum(q.var(0,ddof=1),1e-6));weights.append(len(q)/len(z))
    model.meta['source_denoising']=dict(version=4,mean=mean.tolist(),scale=scale.tolist(),centers=np.asarray(centers).tolist(),variance=np.asarray(variance).tolist(),weights=weights,rows=len(x),seed=620701,iterations=int(fit.n_iter_))

def posterior(model,x,tau,repair=False):
    s=model.meta['source_denoising'];z=(x-array(s['mean']))/array(s['scale']);centers=array(s['centers']);var=array(s['variance']);total=var+tau*tau
    delta=z[:,None,:]-centers[None,:,:];d=np.sum(delta*delta/total[None,:,:],axis=2);logp=-.5*(d+np.log(total).sum(1))+np.log(array(s['weights']));mx=logp.max(1);weight=np.exp(logp-mx[:,None]);norm=weight.sum(1);likelihood=mx+np.log(norm)
    if not repair:return likelihood,d.min(1)
    weight/=norm[:,None];fixed=centers[None,:,:]+delta*var[None,:,:]/total[None,:,:];fixed=np.sum(weight[:,:,None]*fixed,axis=1)*array(s['scale'])+array(s['mean'])
    return fixed,likelihood,d.min(1)

def physical_route(model,x,routes):
    state=model.meta.get('input_alignment');geometry=model.meta.get('source_score_expert',{}).get('geometry')
    if not state or not geometry:return routes
    from stage_recovery import apply_entry
    from source_score_expert import physical_relations
    threshold=array(geometry['physics_threshold']);raw=np.max(abs(physical_relations(x))/threshold,axis=1)
    best=np.ones(len(x));fixed_route=np.full(len(x),-1,dtype=int)
    for index,entry in enumerate([state]+state.get('memories',[])):
        fixed=apply_entry(x,entry);distance=np.max(abs(physical_relations(fixed))/threshold,axis=1)
        use=(distance<best)&(raw>1.);fixed_route[use]=index;best=np.where(use,distance,best)
    if model.meta['source_denoising']['version']>=3:return fixed_route
    return np.where(fixed_route>=0,fixed_route,routes)

def state_of(model):return (model.meta.get('input_alignment') or {}).get('inactive_denoiser')

def spectral_distance(model,x,tau):
    from numeric_runtime import _CACHE,_remember
    ref=model.meta['input_alignment']['reference'];source=ref['covariance'];key=('denoising_eigenvectors',id(source));cached=_CACHE.get(key)
    if cached is None:
        eigenvalues,vectors=np.linalg.eigh(array(source));eigenvalues.flags.writeable=False;vectors.flags.writeable=False
        _remember(key,(source,),(eigenvalues,vectors),eigenvalues.nbytes+vectors.nbytes)
    else:
        _CACHE.move_to_end(key);eigenvalues,vectors=cached[1]
    z=(x-array(ref['mean']))/array(ref['scale'])
    projected=z@vectors[:,:8]
    return np.sum(projected*projected/np.maximum(eigenvalues[:8]+tau*tau,1e-8),axis=1)

def transform(model,x,state):
    from source_score_expert import physical_relations
    fixed,ll,d=posterior(model,x,state['tau'],True)
    thresholds=array(model.meta['source_score_expert']['geometry']['physics_threshold'])
    violation=np.max(abs(physical_relations(x))/thresholds,axis=1)>1.
    keep=violation&(d<=state['support_limit'])
    if 'spectral_limit' in state:keep &= spectral_distance(model,x,state['tau'])<=state['spectral_limit']
    return fixed,keep

def noise_physics(model,x,tau):
    scale=array(model.meta['source_denoising']['scale']);terms=[]
    for offset in (0,17):
        for i,j,k in ((3,11,9),(5,8,9),(12,8,11)):
            i+=offset;j+=offset;k+=offset
            residual=x[:,i]*x[:,j]-x[:,k]
            variance=tau*tau*((scale[i]*x[:,j])**2+(scale[j]*x[:,i])**2+scale[k]**2)+tau**4*scale[i]**2*scale[j]**2
            terms.append(abs(residual)/np.sqrt(np.maximum(variance,1e-20)))
    return np.max(np.stack(terms,1),axis=1)

def noise_support(model,x,state):
    if 'noise_gate' not in state:return np.ones(len(x),dtype=bool)
    gate=state['noise_gate'];value=noise_physics(model,x,gate['tau'])
    return (value>=gate['lower'])&(value<=gate['upper'])

def combine(model,x,p,*,raw=None):
    state=state_of(model)
    if state is None or state['amount']==0:return p
    from stage_recovery import reference_without_expert,apply_short_guard
    support=noise_support(model,x,state)
    if not np.any(support):return p
    fixed,keep=transform(model,x,state)
    if not np.any(keep) and 'risk_guard' not in state:return p
    ref=reference_without_expert(model,model.meta['input_alignment'])
    if raw is None:raw=ref._predict_native(x)
    denoised=ref._predict_native(fixed);keep &= support
    blend=(1-state['amount'])*p+state['amount']*denoised
    if 'risk_guard' in state:
        from source_life_risk import heads
        linear,quadratic,_=heads(ref,fixed);q=np.where(keep,blend,p)
        g=state['risk_guard'];prob={'linear':linear,'quadratic':quadratic,'maximum':np.maximum(linear,quadratic)}[g['mode']]
        protect=(prob>=g['threshold'])&(raw<=g['low'])&support
        return np.where(protect,raw+g['fraction']*(q-raw),q)
    return np.where(keep,apply_short_guard(blend,raw,state['guard']),p)

def validate(model):
    s=model.meta.get('source_denoising')
    if s is None:return
    if set(s)!={'version','mean','scale','centers','variance','weights','rows','seed','iterations'} or s['version'] not in (1,2,3,4) or s['seed']!=620701 or type(s['rows']) is not int or s['rows']<512 or not 1<=s['iterations']<=300:raise ValueError('Invalid source denoising prior')
    for name,shape in [('mean',(34,)),('scale',(34,)),('centers',(16,34)),('variance',(16,34)),('weights',(16,))]:
        a=np.asarray(s[name]);
        if a.shape!=shape or not np.isfinite(a).all() or (name in ('scale','variance','weights') and np.any(a<=0)):raise ValueError('Invalid denoising geometry')
    if not np.isclose(sum(s['weights']),1.,atol=1e-10):raise ValueError('Invalid mixture mass')
    state=state_of(model)
    if state is not None:
        required={'version','tau','amount','support_limit','guard','fit_rows','fit_evaluations','source_sha256'}
        if 'noise_gate' in state:
            required.add('noise_gate');g=state['noise_gate']
            if set(g)!={'tau','lower','upper'} or not 1e-5<=g['tau']<=.3 or not np.isfinite([g['lower'],g['upper']]).all() or not 0<=g['lower']<g['upper']:raise ValueError('Invalid physical noise gate')
        if 'risk_guard' in state:
            required.add('risk_guard');g=state['risk_guard']
            if set(g)!={'mode','threshold','low','fraction'} or g['mode'] not in ('linear','quadratic','maximum') or g['threshold'] not in (.1,.25,.5,.75,.9) or g['low'] not in (30.,120.,500.,1000.,1e9) or g['fraction'] not in (0.,.1,.25):raise ValueError('Invalid denoising risk guard')
        if 'spectral_limit' in state:
            required.add('spectral_limit')
            if not np.isfinite(state['spectral_limit']) or state['spectral_limit']<=0:raise ValueError('Invalid spectral support')
        if set(state)!=required or state['version']!=1 or not 1e-5<=state['tau']<=1. or state['amount'] not in (.25,.5,.75,1.) or not np.isfinite(state['support_limit']) or state['support_limit']<=0:raise ValueError('Invalid current denoiser')
        g=state['guard']
        if set(g)!={'low','high','fraction'} or g['low'] not in (30.,60.,120.,240.,500.,1000.) or g['high'] not in (60.,120.,240.,360.,500.,750.,1000.,1500.,1e9) or g['fraction'] not in (0.,.05,.1,.25,.5):raise ValueError('Invalid denoising reference guard')
        if type(state['fit_rows']) is not int or state['fit_rows']<512 or type(state['fit_evaluations']) is not int or state['fit_evaluations']<1 or len(state['source_sha256'])!=64:raise ValueError('Invalid denoising source proof')

def offer(key,model,plans,training):
    if key=='B' and model.meta.get('source_denoising',{}).get('version',0)>=3 and 'sensor_recalibration' in plans:
        from stage_recovery import apply_entry
        from source_score_expert import physical_relations
        proposal=plans['sensor_recalibration'].get('_input_alignment')
        if proposal:
            fixed=apply_entry(training['x'],proposal);threshold=array(model.meta['source_score_expert']['geometry']['physics_threshold'])
            supported=np.max(abs(physical_relations(fixed))/threshold,axis=1)<=1.
            if np.mean(supported)<.8:plans={name:value for name,value in plans.items() if name!='sensor_recalibration'}
    if key!='B' or not model.meta.get('source_denoising') or not model.meta.get('input_alignment',{}).get('identity_model') or state_of(model) is not None:return plans
    from stage_recovery import route_indices
    from source_score_expert import physical_relations
    if np.mean(route_indices(model,training['x'])<0)<.8:return plans
    threshold=array(model.meta['source_score_expert']['geometry']['physics_threshold'])
    if np.mean(np.max(abs(physical_relations(training['x']))/threshold,axis=1)>1)<.8:return plans
    return {'source_gaussian_denoising':dict(_source_denoising=True,hidden=model.meta['hidden'],max_epochs=32,min_epochs=1,learning_rate=.01,patience=1,input_dropout=0.,strategy='source_gaussian_noise_likelihood_and_bounded_reference_selection'),**plans}

def execute(model,training,validation,plan,directory,seconds,*,measure,improves,write_json):
    from scipy.optimize import minimize_scalar
    from source_life_risk import heads
    from stage_recovery import route_indices
    from stage_recovery import reference_without_expert,apply_short_guard
    from source_score_expert import parameter_footprint
    started=time.monotonic();before=measure('B',model,validation);ref=reference_without_expert(model,model.meta['input_alignment']);x=validation['x'];y=validation['y'];p=model.predict(x);p0=ref._predict_native(x);short=y<=30;inactive=route_indices(model,x)<0
    def metric(q,mask=None):
        e=q-y if mask is None else q[mask]-y[mask];return dict(rmse=float(np.sqrt(np.mean(e*e))),mae=float(np.mean(abs(e))))
    tail=metric(p0,short);parent_tail=metric(p,short);limit={k:min(tail[k],parent_tail[k]) for k in tail}
    fit=minimize_scalar(lambda t:-float(np.mean(posterior(model,training['x'],np.exp(t))[0])),bounds=(np.log(1e-5),np.log(.3)),method='bounded',options={'maxiter':32,'xatol':.05})
    estimated=float(np.exp(fit.x));taus=sorted(set([.01,.03,.1]+[float(np.clip(estimated*f,1e-5,1.)) for f in (.5,1.,2.)]));best=before;selected=None;choices=[];fitproof=hashlib.sha256(training['x'].tobytes()).hexdigest()
    for tau in taus:
        _,distance=posterior(model,training['x'],tau);state=dict(version=1,tau=tau,amount=.5,support_limit=float(np.quantile(distance,.999)),guard=dict(low=30.,high=240.,fraction=.25),fit_rows=len(training['y']),fit_evaluations=int(fit.nfev),source_sha256=fitproof)
        state['spectral_limit']=float(np.quantile(spectral_distance(model,training['x'],tau),.999))
        physics=noise_physics(model,training['x'],estimated);state['noise_gate']=dict(tau=estimated,lower=float(np.min(physics))*.5,upper=float(np.quantile(physics,.999)))
        support=noise_support(model,x,state)
        fixed,keep=transform(model,x,state);keep &= inactive&support;denoised=ref._predict_native(fixed);feasible=0;local_best=None;linear,quadratic,_=heads(ref,fixed)
        for amount in (.25,.5,.75,1.):
            proposed=(1-amount)*p+amount*denoised
            for low in (30.,60.,120.,240.,500.,1000.):
                for high in (60.,120.,240.,360.,500.,750.,1000.,1500.,1e9):
                    for fraction in (0.,.05,.1,.25,.5):
                        guard=dict(low=low,high=high,fraction=fraction);q=np.where(keep,apply_short_guard(proposed,p0,guard),p);v=metric(q);t=metric(q,short)
                        if all(t[k]<=limit[k]+1e-10 for k in t) and improves('B',v,before,plan):
                            feasible+=1
                            if v['rmse']<best['rmse']:
                                best=v;selected=dict(state,amount=amount,guard=guard);local_best=v
        for amount in (.25,.5,.75,1.):
            proposed=np.where(keep,(1-amount)*p+amount*denoised,p)
            for mode,prob in [('linear',linear),('quadratic',quadratic),('maximum',np.maximum(linear,quadratic))]:
                for threshold in (.1,.25,.5,.75,.9):
                    for low in (30.,120.,500.,1000.,1e9):
                        protect=(prob>=threshold)&(p0<=low)&inactive&support
                        for fraction in (0.,.1,.25):
                            q=np.where(protect,p0+fraction*(proposed-p0),proposed);v=metric(q);t=metric(q,short)
                            if all(t[k]<=limit[k]+1e-10 for k in t) and improves('B',v,before,plan):
                                feasible+=1
                                if v['rmse']<best['rmse']:
                                    best=v;selected=dict(state,amount=amount,risk_guard=dict(mode=mode,threshold=threshold,low=low,fraction=fraction));local_best=v
        choices.append(dict(tau=tau,active_fraction=float(keep.mean()),feasible=feasible,best=local_best))
    candidate=copy.deepcopy(model);count=parameter_footprint(model,model.meta['input_alignment'])
    if selected:
        candidate.meta['input_alignment']['inactive_denoiser']=selected;candidate.validate();count=parameter_footprint(candidate,candidate.meta['input_alignment'])
        if count>99936:selected=None;best=before
        else:
            actual=measure('B',candidate,validation)
            for name in best:np.testing.assert_allclose(actual[name],best[name],rtol=1e-10,atol=1e-9)
            candidate.save(directory/'checkpoint.npz')
    elapsed=time.monotonic()-started;result=dict(parent=before,selected=best,best_epoch=int(fit.nfev) if selected else 0,epochs=int(fit.nfev),trace=[dict(epoch=int(fit.nfev),validation=best)],seconds=elapsed,total_seconds=elapsed,preparation_seconds=0.,budget_seconds=seconds,search_complete=True,migration_max_delta=0.,optimizer_preserved=True,nasa_guard_enforced=False,
        source_gaussian_denoising=dict(training_algorithm='current_source_gaussian_noise_maximum_likelihood',noise_estimate=estimated,source_likelihood_evaluations=int(fit.nfev),inherited_optimizer_steps_added=0,source_rows=len(training['y']),total_parameters_including_geometry=count,choices=choices,selected=selected,short_reference=tail,short_limit=limit))
    write_json(directory/'training.json',result);return result
