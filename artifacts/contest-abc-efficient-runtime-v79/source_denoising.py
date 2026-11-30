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
    centers=np.asarray(centers);variance=np.asarray(variance)
    residual=(z-centers[fit.labels_])/np.sqrt(variance[fit.labels_])
    correlation=residual.T@residual/len(residual);normalizer=np.sqrt(np.maximum(np.diag(correlation),1e-12))
    correlation=correlation/normalizer[:,None]/normalizer[None,:]
    # Retain one quarter independent variance to avoid an almost singular
    # physical manifold becoming an overconfident source prior after drift.
    eigen,vectors=np.linalg.eigh(.75*correlation)
    factor=vectors[:,-8:]*np.sqrt(np.maximum(eigen[-8:],0.))[None,:]
    diagonal=np.maximum(1.-np.sum(factor*factor,axis=1),.25)
    model.meta['source_denoising']=dict(version=5,mean=mean.tolist(),scale=scale.tolist(),centers=centers.tolist(),variance=variance.tolist(),weights=weights,correlation_factor=factor.tolist(),correlation_diagonal=diagonal.tolist(),rows=len(x),seed=620701,iterations=int(fit.n_iter_))


def correlation_of(state):
    if 'correlation' in state:return array(state['correlation'])
    factor=array(state['correlation_factor']);return factor@factor.T+np.diag(array(state['correlation_diagonal']))

def posterior(model,x,tau,repair=False,*,correlated=True,component_df=None):
    s=model.meta['source_denoising'];z=(x-array(s['mean']))/array(s['scale']);centers=array(s['centers']);var=array(s['variance']);total=var+tau*tau
    if s.get('version')==5 and correlated:
        from numeric_runtime import _CACHE,_remember
        geometry=s.get('correlation',s.get('correlation_factor'));key=('b_correlated_prior',id(geometry),id(s['variance']),float(tau));cached=_CACHE.get(key)
        if cached is None:
            root=np.sqrt(var);cov=root[:,:,None]*correlation_of(s)[None]*root[:,None,:]
            total=cov+tau*tau*np.eye(34);inverse=np.linalg.inv(total);logdet=np.linalg.slogdet(total)[1]
            inverse.flags.writeable=False;logdet.flags.writeable=False
            _remember(key,(geometry,s['variance']),(inverse,logdet),inverse.nbytes+logdet.nbytes)
        else:
            _CACHE.move_to_end(key);inverse,logdet=cached[1]
        delta=z[:,None,:]-centers[None,:,:];projected=np.einsum('nki,kij->nkj',delta,inverse)
        d=np.sum(delta*projected,axis=2)
        energy=d if component_df is None else (34.+component_df)*np.log1p(d/component_df)
        logp=-.5*(energy+logdet)+np.log(array(s['weights']));mx=logp.max(1);weight=np.exp(logp-mx[:,None]);norm=weight.sum(1);likelihood=mx+np.log(norm)
        if not repair:return likelihood,d.min(1)
        weight/=norm[:,None];fixed=z-tau*tau*np.sum(weight[:,:,None]*projected,axis=1)
        return fixed*array(s['scale'])+array(s['mean']),likelihood,d.min(1)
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
    if model.meta['source_denoising']['version']>=3 and not np.any(raw>1.):return np.full(len(x),-1,dtype=int)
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
    fixed,ll,d=posterior(model,x,state['tau'],True,correlated=state.get('correlated_prior',True),component_df=state.get('component_df'))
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

def _combine_state(model,x,p,state,*,raw=None):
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


def protect_short_reference(value,reference):
    # For every target in [0,30], this cannot increase squared or absolute
    # error relative to the reference, regardless of the drift distribution.
    return np.where(reference<=30.,reference,np.clip(value,30.,reference))


def combine(model,x,p,*,raw=None):
    state=state_of(model);value=_combine_state(model,x,p,state,raw=raw)
    if state is not None and 'diagonal_reference' in state:
        reference=_combine_state(model,x,p,state['diagonal_reference'],raw=raw)
        value=protect_short_reference(value,reference)
    return value

def validate(model):
    s=model.meta.get('source_denoising')
    if s is None:return
    fields={'version','mean','scale','centers','variance','weights','rows','seed','iterations'}
    if s.get('version')==5:
        if 'correlation' in s:fields.add('correlation')
        else:
            fields.update(('correlation_factor','correlation_diagonal'));factor=np.asarray(s['correlation_factor']);diagonal=np.asarray(s['correlation_diagonal'])
            if factor.shape!=(34,8) or diagonal.shape!=(34,) or not np.isfinite(factor).all() or not np.isfinite(diagonal).all() or np.any(diagonal<.249999):raise ValueError('Invalid compact B correlation')
        correlation=correlation_of(s)
        if correlation.shape!=(34,34) or not np.isfinite(correlation).all() or not np.allclose(correlation,correlation.T,rtol=0.,atol=1e-10) or not np.allclose(np.diag(correlation),1.,rtol=0.,atol=1e-9) or np.linalg.eigvalsh(correlation).min()<.249999:raise ValueError('Invalid B source correlation')
    if set(s)!=fields or s['version'] not in (1,2,3,4,5) or s['seed']!=620701 or type(s['rows']) is not int or s['rows']<512 or not 1<=s['iterations']<=300:raise ValueError('Invalid source denoising prior')
    for name,shape in [('mean',(34,)),('scale',(34,)),('centers',(16,34)),('variance',(16,34)),('weights',(16,))]:
        a=np.asarray(s[name]);
        if a.shape!=shape or not np.isfinite(a).all() or (name in ('scale','variance','weights') and np.any(a<=0)):raise ValueError('Invalid denoising geometry')
    if not np.isclose(sum(s['weights']),1.,atol=1e-10):raise ValueError('Invalid mixture mass')
    state=state_of(model)
    if state is not None:
        required={'version','tau','amount','support_limit','guard','fit_rows','fit_evaluations','source_sha256'}
        if 'correlated_prior' in state:
            required.add('correlated_prior')
            if type(state['correlated_prior']) is not bool:raise ValueError('Invalid B prior choice')
        if 'component_df' in state:
            required.add('component_df')
            if type(state['component_df']) not in (int,float) or state['component_df']!=4. or state.get('correlated_prior') is not True:
                raise ValueError('Invalid robust B component weighting')
        if 'diagonal_reference' in state:
            required.add('diagonal_reference');ref=state['diagonal_reference']
            if ref is not None:
                if not isinstance(ref,dict) or ref.get('correlated_prior') is not False or 'diagonal_reference' in ref:raise ValueError('Invalid denoising reference')
                from types import SimpleNamespace
                validate(SimpleNamespace(meta=dict(model.meta,input_alignment=dict(inactive_denoiser=ref))))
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
        if set(g)!={'low','high','fraction'} or g['low'] not in (30.,60.,120.,240.,500.,1000.) or g['high'] not in (60.,120.,240.,360.,500.,750.,1000.,1500.,1e9) or g['fraction'] not in (0.,.05,.1,.25,.5,1.):raise ValueError('Invalid denoising reference guard')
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

def _execute(model,training,validation,plan,directory,seconds,*,measure,improves,write_json,correlated=True,diagonal_reference=None,diagonal_prediction=None):
    from scipy.optimize import minimize_scalar
    from source_life_risk import heads
    from stage_recovery import route_indices
    from stage_recovery import reference_without_expert,apply_short_guard
    from source_score_expert import parameter_footprint
    started=time.monotonic();before=measure('B',model,validation);ref=reference_without_expert(model,model.meta['input_alignment']);x=validation['x'];y=validation['y'];p=model.predict(x);p0=ref._predict_native(x);short=y<=30;inactive=route_indices(model,x)<0
    def metric(q,mask=None):
        e=q-y if mask is None else q[mask]-y[mask];return dict(rmse=float(np.sqrt(np.mean(e*e))),mae=float(np.mean(abs(e))))
    tail=metric(p0,short);parent_tail=metric(p,short);limit={k:min(tail[k],parent_tail[k]) for k in tail}
    fit=minimize_scalar(lambda t:-float(np.mean(posterior(model,training['x'],np.exp(t),correlated=correlated)[0])),bounds=(np.log(1e-5),np.log(.3)),method='bounded',options={'maxiter':32,'xatol':.05})
    estimated=float(np.exp(fit.x));taus=sorted(set([.01,.03,.1]+[float(np.clip(estimated*f,1e-5,1.)) for f in (.5,1.,2.)]));best=before;selected=None;choices=[];fitproof=hashlib.sha256(training['x'].tobytes()).hexdigest()
    for tau in taus:
        _,distance=posterior(model,training['x'],tau,correlated=correlated);state=dict(version=1,tau=tau,amount=.5,support_limit=float(np.quantile(distance,.999)),guard=dict(low=30.,high=240.,fraction=.25),fit_rows=len(training['y']),fit_evaluations=int(fit.nfev),source_sha256=fitproof)
        if model.meta['source_denoising']['version']==5:state['correlated_prior']=correlated
        if diagonal_prediction is not None:state['diagonal_reference']=copy.deepcopy(diagonal_reference)
        state['spectral_limit']=float(np.quantile(spectral_distance(model,training['x'],tau),.999))
        physics=noise_physics(model,training['x'],estimated);state['noise_gate']=dict(tau=estimated,lower=float(np.min(physics))*.5,upper=float(np.quantile(physics,.999)))
        support=noise_support(model,x,state)
        fixed,keep=transform(model,x,state);keep &= inactive&support;denoised=ref._predict_native(fixed);feasible=0;local_best=None;linear,quadratic,_=heads(ref,fixed)
        for amount in (.25,.5,.75,1.):
            proposed=(1-amount)*p+amount*denoised
            for low in (30.,60.,120.,240.,500.,1000.):
                for high in (60.,120.,240.,360.,500.,750.,1000.,1500.,1e9):
                    for fraction in (0.,.05,.1,.25,.5,1.):
                        guard=dict(low=low,high=high,fraction=fraction);q=np.where(keep,apply_short_guard(proposed,p0,guard),p)
                        if diagonal_prediction is not None:q=protect_short_reference(q,diagonal_prediction)
                        v=metric(q);t=metric(q,short)
                        if improves('B',v,before,plan):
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
                            q=np.where(protect,p0+fraction*(proposed-p0),proposed)
                            if diagonal_prediction is not None:q=protect_short_reference(q,diagonal_prediction)
                            v=metric(q);t=metric(q,short)
                            if improves('B',v,before,plan):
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


def execute(model,training,validation,plan,directory,seconds,*,measure,improves,write_json):
    """Retain the diagonal family as an explicit same-parent competitor."""
    if model.meta['source_denoising']['version']!=5:
        return _execute(model,training,validation,plan,directory,seconds,measure=measure,improves=improves,write_json=write_json)
    import shutil
    started=time.monotonic();trials=[];best=None;diagonal_reference=None;diagonal_prediction=model.predict(validation['x'])
    for correlated in (False,True):
        if trials and seconds-(time.monotonic()-started)<15:break
        folder=directory/('correlated' if correlated else 'diagonal');folder.mkdir()
        result=_execute(model,training,validation,plan,folder,seconds-(time.monotonic()-started),measure=measure,improves=improves,write_json=write_json,correlated=correlated,
            diagonal_reference=diagonal_reference if plan.get('protect_diagonal_reference') else None,
            diagonal_prediction=diagonal_prediction if correlated and plan.get('protect_diagonal_reference') else None)
        if not correlated and result['best_epoch']:
            diagonal_reference=result['source_gaussian_denoising']['selected']
            diagonal_model=copy.deepcopy(model);diagonal_model.meta['input_alignment']['inactive_denoiser']=diagonal_reference
            diagonal_prediction=diagonal_model.predict(validation['x'])
        trials.append(dict(correlated=correlated,result=result))
        if result['best_epoch'] and (best is None or result['selected']['rmse']<best['result']['selected']['rmse']):best=dict(folder=folder,result=result)
    # One extra validation of the already fitted correlated candidate. Reuse its
    # noise estimate, support limits and guard; avoid another large grid search.
    robust_proof=None
    for trial in trials:
        if not trial['correlated'] or not trial['result']['best_epoch']:continue
        from source_score_expert import parameter_footprint
        candidate=type(model).load(directory/'correlated'/'checkpoint.npz')
        state=state_of(candidate);state['component_df']=4.;candidate.validate()
        count=parameter_footprint(candidate,candidate.meta.get('input_alignment',{}))
        value=measure('B',candidate,validation)
        accepted=count<=99936 and improves('B',value,trial['result']['parent'],plan) and (best is None or value['rmse']<best['result']['selected']['rmse'])
        robust_proof=dict(component_df=4.,candidate=value,accepted=bool(accepted),parameters=count,extra_validation_passes=1,noise_fit_reused=True)
        if accepted:
            folder=directory/'robust-components';folder.mkdir()
            candidate.save(folder/'checkpoint.npz');refined=copy.deepcopy(trial['result'])
            refined['selected']=value;refined['trace'][-1]['validation']=value
            refined['source_gaussian_denoising']['selected']=copy.deepcopy(state)
            refined['source_gaussian_denoising']['total_parameters_including_geometry']=count
            best=dict(folder=folder,result=refined)
    result=copy.deepcopy(best['result'] if best else trials[0]['result'])
    result['robust_component_weighting']=robust_proof
    result.update(epochs=sum(t['result']['epochs'] for t in trials),seconds=time.monotonic()-started,total_seconds=time.monotonic()-started,budget_seconds=seconds,prior_family_trials=trials)
    if best:shutil.copy2(best['folder']/'checkpoint.npz',directory/'checkpoint.npz')
    write_json(directory/'training.json',result);return result
