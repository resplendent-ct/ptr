"""Source-only maximum-margin heads with a NumPy SMO optimizer and pointwise fusion."""
import hashlib,math
import numpy as np
from numeric_runtime import array as fixed_array,squared_norms
import gas_experts
NAMES=('margin_static_coef','margin_static_bias','margin_dynamic_coef','margin_dynamic_bias')


def raw(x,kind):
    logs=np.log(np.maximum(abs(x),1e-6)).reshape(-1,16,8)
    if kind=='normalized':return logs[:,:,1]
    if kind=='split_kinetics':
        v=logs[:,:,2:].reshape(-1,16,2,3);return (v-v.mean(3,keepdims=True)).reshape(-1,96)
    raise ValueError('Unknown maximum-margin features')


def transform(x,state):return ((raw(x,state['kind'])-state['mean'])/state['scale'])@fixed_array(state['metric'])
def features(x,state):return gas_experts.kernel(transform(x,state),fixed_array(state['centers']),state['gamma'],reference_norms=squared_norms(state['centers']))
def softmax(z):
    v=np.exp(z-z.max(1,keepdims=True));return v/v.sum(1,keepdims=True)


def solve_binary(kernel,y,c,tolerance=1e-7,max_iterations=200000):
    """Solve box-constrained SVM dual with pair updates preserving y.T alpha=0."""
    n=len(y);labels=np.where(y,1.,-1.);counts=np.array([(labels<0).sum(),(labels>0).sum()])
    if not counts.min():raise ValueError('Binary source task lacks a class')
    bounds=c*n/(2*counts[(labels>0).astype(int)]);a=np.zeros(n);f=np.zeros(n);diagonal=np.diag(kernel)
    for iteration in range(max_iterations):
        up=((labels>0)&(a<bounds-1e-12))|((labels<0)&(a>1e-12))
        low=((labels>0)&(a>1e-12))|((labels<0)&(a<bounds-1e-12))
        score=labels-f;i=int(np.argmax(np.where(up,score,-np.inf)));low_ids=np.flatnonzero(low)
        gap=score[i]-score[low_ids]
        if float(gap.max())<tolerance:break
        curvature=np.maximum(diagonal[i]+diagonal[low_ids]-2*kernel[i,low_ids],1e-12)
        # Best feasible pair by predicted quadratic decrease.
        limit_i=bounds[i]-a[i] if labels[i]>0 else a[i]
        limit_j=np.where(labels[low_ids]>0,a[low_ids],bounds[low_ids]-a[low_ids])
        step=np.minimum(np.maximum(gap/curvature,0.),np.minimum(limit_i,limit_j))
        improvement=step*gap-.5*curvature*step*step;at=int(np.argmax(improvement));j=int(low_ids[at]);t=float(step[at])
        if t<=0:raise ValueError('Maximum-margin optimizer stalled')
        a[i]+=labels[i]*t;a[j]-=labels[j]*t;f+=t*(kernel[:,i]-kernel[:,j])
    else:raise ValueError('Maximum-margin optimizer failed to converge')
    free=(a>1e-8)&(a<bounds-1e-8)
    intercept=float(np.mean((labels-f)[free])) if free.any() else float((score[up].max()+score[low].min())/2)
    if abs(float(a@labels))>1e-7:raise ValueError('SVM equality constraint violated')
    coef=a*labels
    return coef,intercept,dict(iterations=iteration+1,kkt_gap=float(gap.max()),dual_equality_error=abs(float(a@labels)))


def source_indices(y,maximum=512):
    if len(y)<=maximum:return np.arange(len(y))
    labels=np.unique(y);per=maximum//len(labels);ids=[]
    for label in labels:
        group=np.flatnonzero(y==label);ids.extend(group[np.linspace(0,len(group)-1,min(per,len(group)),dtype=int)].tolist())
    return np.asarray(ids,dtype=int)


def content_source_indices(x, y, maximum):
    """Stable, class-stratified content sample, including all rows if affordable."""
    ordered=sorted(range(len(y)),key=lambda i:(int(y[i]),hashlib.sha256(np.asarray(x[i],dtype='<f8').tobytes()).digest()))
    if len(y)<=maximum:
        return np.asarray(ordered,dtype=int)
    groups=[np.asarray([i for i in ordered if y[i]==label],dtype=int) for label in np.unique(y)]
    quotas=np.zeros(len(groups),dtype=int)
    for _ in range(maximum):
        available=[j for j,g in enumerate(groups) if quotas[j]<len(g)]
        chosen=min(available,key=lambda j:(quotas[j],j));quotas[chosen]+=1
    return np.concatenate([g[np.linspace(0,len(g)-1,q,dtype=int)] for g,q in zip(groups,quotas) if q])


def initialize(model,x,y,spec):
    if 'gas_margin_heads' in model.meta:raise ValueError('Margin heads already initialized')
    states={}
    for name,kind,shrink,c,mult in [('static','normalized',.1,10.,1.),('dynamic','split_kinetics',1.,1.,.25)]:
        shrink=spec.get(name+'_shrink',shrink);c=spec.get(name+'_C',c)
        if not 0 < shrink <= 1 or not 0 < c <= 100:
            raise ValueError('Invalid source margin hyperparameter')
        value=raw(x,kind);mean=value.mean(0);scale=value.std(0);scale[scale<1e-12]=1.;z=(value-mean)/scale;metric=np.eye(z.shape[1])
        if name=='static':
            residual=z.copy()
            for label in range(6):
                if np.any(y==label):residual[y==label]-=z[y==label].mean(0)
            cov=residual.T@residual/len(residual);cov=(1-shrink)*cov+shrink*np.eye(len(cov))*np.trace(cov)/len(cov)
            eigen,U=np.linalg.eigh(cov);metric=U@np.diag(1/np.sqrt(np.maximum(eigen,1e-8)))@U.T
        centers=(z@metric)[source_indices(y)];gamma=1./np.mean(np.sum(centers**2,axis=1)) if name=='static' else mult/centers.shape[1]
        gamma *= spec.get(name+'_gamma_scale',1.)
        states[name]=dict(kind=kind,mean=mean.tolist(),scale=scale.tolist(),metric=metric.tolist(),centers=centers.tolist(),gamma=float(gamma),C=c)
        for key,shape in [(f'margin_{name}_coef',(len(centers),6)),(f'margin_{name}_bias',(6,))]:
            for group in (model.params,model.first,model.second):group[key]=np.zeros(shape,dtype=np.float64)
    model.meta['gas_margin_heads']=dict(version=1,heads=states,weights=spec['weights'],cutoff_factor=spec['cutoff_factor'],width=spec['width'],steps=0,strength=0.,ramp_epochs=spec.get('ramp_epochs',4),step_size=.5,optimizer='source_svm_damped_step')
    model.meta['parameter_count']=sum(v.size for v in model.params.values());model.validate()


def validate(model):
    cfg=model.meta['gas_margin_heads'];expected={'version','heads','weights','cutoff_factor','width','steps','strength','ramp_epochs','step_size','optimizer'}
    optional={'fit_maximum','kernel_geometry','global_adaptation'}
    if not isinstance(cfg,dict) or not expected<=set(cfg) or set(cfg)-expected-optional or cfg.get('version')!=1 or cfg.get('optimizer')!='source_svm_damped_step':raise ValueError('Invalid maximum-margin schema')
    if type(cfg.get('fit_maximum',512)) is not int or not 512<=cfg.get('fit_maximum',512)<=4096:raise ValueError('Invalid margin fit budget')
    if cfg.get('kernel_geometry','legacy') not in ('legacy','rkhs'):raise ValueError('Invalid margin kernel geometry')
    if 'global_adaptation' in cfg:
        state=cfg['global_adaptation']
        if set(state)!={'steps','strength','maximum','ramp_epochs'} or type(state['steps']) is not int or state['steps']<0 or type(state['ramp_epochs']) is not int or not 1<=state['ramp_epochs']<=64:raise ValueError('Invalid global adaptation age')
        if not 0<state['maximum']<=.95 or not math.isclose(state['strength'],state['maximum']*min(1.,state['steps']/state['ramp_epochs']),abs_tol=1e-12):raise ValueError('Invalid global adaptation strength')
    if not model.meta.get('gas_support_guard'):raise ValueError('Maximum-margin branch requires inherited guard')
    weights=np.asarray(cfg['weights'],dtype=float)
    if weights.shape!=(3,) or not np.isfinite(weights).all() or np.any(weights<0) or not math.isclose(float(weights.sum()),1.,abs_tol=1e-12):raise ValueError('Invalid maximum-margin mixture')
    for key,lo,hi in [('cutoff_factor',0.,1.),('width',0.,1.),('strength',0.,1.),('step_size',0.,1.)]:
        v=cfg[key]
        if type(v) not in (int,float) or not math.isfinite(v) or not lo<=v<=hi:raise ValueError('Invalid maximum-margin numeric state')
    if cfg['cutoff_factor']==0 or cfg['step_size']==0 or type(cfg['steps']) is not int or cfg['steps']<0 or type(cfg['ramp_epochs']) is not int or not 1<=cfg['ramp_epochs']<=64:raise ValueError('Invalid maximum-margin age')
    if not math.isclose(cfg['strength'],min(1.,cfg['steps']/cfg['ramp_epochs']),abs_tol=1e-15):raise ValueError('Maximum-margin ramp mismatch')
    states=cfg['heads'];shapes={}
    if not isinstance(states,dict) or set(states)!={'static','dynamic'}:raise ValueError('Invalid maximum-margin heads')
    for name,kind,dim in [('static','normalized',16),('dynamic','split_kinetics',96)]:
        state=states[name];centers=np.asarray(state.get('centers'),dtype=float)
        if state.get('kind')!=kind or centers.ndim!=2 or centers.shape[1]!=dim or not 1<=len(centers)<=1024 or not np.isfinite(centers).all():raise ValueError('Invalid maximum-margin references')
        for key,shape in [('mean',(dim,)),('scale',(dim,)),('metric',(dim,dim))]:
            a=np.asarray(state.get(key),dtype=float)
            if a.shape!=shape or not np.isfinite(a).all() or (key=='scale' and np.any(a<=0)):raise ValueError('Invalid maximum-margin transform')
        for key,hi in [('C',100.),('gamma',10.)]:
            v=state.get(key)
            if type(v) not in (float,int) or not math.isfinite(v) or not 0<v<=hi:raise ValueError('Invalid maximum-margin objective')
        shapes[f'margin_{name}_coef']=(len(centers),6);shapes[f'margin_{name}_bias']=(6,)
    return shapes


def extend_source_dictionary(model, x, maximum=512, max_new=64):
    """Append current-source references with zero coefficients; keep old state."""
    evidence = {}
    for name, state in model.meta['gas_margin_heads']['heads'].items():
        centers = np.asarray(state['centers']); z = transform(x, state)
        # A deterministic geometric rule ignores row IDs and labels.
        z = np.unique(z, axis=0)
        distance = np.maximum(0., np.square(z).sum(1)[:,None] + np.square(centers).sum(1)[None,:] - 2*z@centers.T).min(1)
        threshold = 1e-8
        initial_uncovered = int(np.sum(distance > threshold))
        added = []
        for _ in range(min(max_new, maximum-len(centers))):
            index = int(np.argmax(distance))
            if distance[index] <= threshold:
                break
            point = z[index].copy(); added.append(point)
            distance = np.minimum(distance, np.square(z-point).sum(1))
        if added:
            state['centers'] = np.concatenate([centers, np.asarray(added)]).tolist()
            key = f'margin_{name}_coef'
            for group in (model.params, model.first, model.second):
                group[key] = np.concatenate([group[key], np.zeros((len(added), 6))])
        evidence[name] = dict(old_centers=len(centers), added=len(added), nonreference_source_rows=initial_uncovered,
                             remaining_nonreference_rows=int(np.sum(distance > threshold)),
                             nearest_squared_distance_quantiles=np.quantile(distance,[0,.5,.9,.99,1.]).tolist(),
                             exact_reference_count_is_not_prediction_coverage=True)
    model.meta['parameter_count'] = sum(a.size for a in model.params.values())
    model._margin_fit_cache = {}
    model.validate()
    return evidence


def fit_epoch(model,x,y):
    cfg=model.meta['gas_margin_heads']
    subset=(content_source_indices(x,y,cfg['fit_maximum']) if 'fit_maximum' in cfg else source_indices(y))
    source_count=len(y);x=x[subset];y=y[subset]
    ref=cfg['heads']['static'];z=transform(x,ref);centers=np.asarray(ref['centers'])
    if z.shape==centers.shape and not np.allclose(z,centers,rtol=0,atol=1e-10):
        # One-to-one nearest matches in source coordinates; duplicates use fixed-basis continuation.
        distance=np.max(abs(z[:,None,:]-centers[None,:,:]),axis=2);assignment=distance.argmin(0)
        if len(np.unique(assignment))==len(x) and np.all(distance[assignment,np.arange(len(x))]<1e-10):x=x[assignment];y=y[assignment]
    digest=hashlib.sha256(x.tobytes()+y.tobytes()).hexdigest();cached=getattr(model,'_margin_fit_cache',{})
    loss=0.;details={}
    for name,state in cfg['heads'].items():
        key=(name,digest,state['C'],cfg.get('kernel_geometry','legacy'))
        if key not in cached:
            phi=features(x,state)
            centers=np.asarray(state['centers']);z=transform(x,state)
            same=phi.shape==(len(x),len(x)) and np.allclose(z,centers,rtol=0,atol=1e-10)
            # A changed public projection continues the fixed source dictionary
            # by solving a linear SVM in its kernel-feature space. No refit of
            # inherited means, scales, metric or references.
            projection=None
            if same:
                kernel=phi
            elif cfg.get('kernel_geometry')=='rkhs':
                gram=gas_experts.kernel(centers,centers,state['gamma'])
                gram.flat[::len(gram)+1]+=1e-6
                projection=np.linalg.solve(gram,phi.T)
                kernel=phi@projection;kernel=(kernel+kernel.T)/2
            else:
                kernel=phi@phi.T
            coef=np.empty((len(centers),6));bias=np.empty(6);proof=[]
            for label in range(6):
                if not np.any(y==label) or np.all(y==label):
                    coef[:,label]=model.params[f'margin_{name}_coef'][:,label];bias[label]=model.params[f'margin_{name}_bias'][label]
                    proof.append(dict(source_fit_mode='class_absent_or_only_class_preserved',iterations=0));continue
                dual,bias[label],item=solve_binary(kernel,y==label,state['C'])
                coef[:,label]=dual if same else projection@dual if projection is not None else phi.T@dual
                item['source_fit_mode']='reference_rbf_svm' if same else 'nystrom_rkhs_svm' if projection is not None else 'fixed_dictionary_linear_svm'
                item.update(source_rows=source_count,fit_rows=len(y),reference_rows=len(centers));proof.append(item)
            cached[key]=(phi,coef,bias,proof)
        phi,coef,bias,proof=cached[key];a=f'margin_{name}_coef';b=f'margin_{name}_bias';step=cfg['step_size']
        model.params[a]+=step*(coef-model.params[a]);model.params[b]+=step*(bias-model.params[b])
        logits=phi@model.params[a]+model.params[b];sign=2*np.eye(6)[y]-1
        loss+=float(np.maximum(0.,1-sign*logits).mean());details[name]=proof
    model._margin_fit_cache=cached;cfg['steps']+=1;cfg['strength']=min(1.,cfg['steps']/cfg['ramp_epochs'])
    if 'global_adaptation' in cfg:
        state=cfg['global_adaptation'];state['steps']+=1
        state['strength']=state['maximum']*min(1.,state['steps']/state['ramp_epochs'])
    return loss,details


def probabilities(model,x):
    return {name:softmax(features(x,state)@model.params[f'margin_{name}_coef']+model.params[f'margin_{name}_bias']) for name,state in model.meta['gas_margin_heads']['heads'].items()}


def routing(model,support):
    cfg=model.meta['gas_margin_heads'];threshold=cfg['cutoff_factor']*model.meta['gas_support_guard']['source_reference']
    v=(support<threshold).astype(float) if cfg['width']==0 else np.clip((threshold-support)/cfg['width'],0.,1.)
    return cfg['strength']*v


def predict(model,x,base,shared=None):
    cfg=model.meta['gas_margin_heads']
    if not cfg['strength']:return base
    phi=None if shared is None else shared.get('toluene_coef')
    if phi is None:phi=gas_experts.features(x,model.meta['gas_experts']['toluene_coef'])
    support=phi.max(1);alpha=routing(model,support)
    global_strength=cfg.get('global_adaptation',{}).get('strength',0.)
    if not np.any(alpha) and not global_strength:return base
    ids=np.arange(len(x)) if global_strength else np.flatnonzero(alpha)
    ps=probabilities(model,x[ids]);w=cfg['weights'];proposal=w[0]*base[ids]+w[1]*ps['static']+w[2]*ps['dynamic']
    result=base.copy();a=alpha[ids,None];result[ids]=(1-a)*base[ids]+a*proposal
    if global_strength:
        result=(1-global_strength)*result+global_strength*((2/3)*ps['static']+(1/3)*ps['dynamic'])
    return result


def mixture_loss(gradient,base,y,alpha,head_probability,weights,class_weights=None,global_strength=0.):
    """CE chain rule for the final arithmetic mixture; head evidence held fixed."""
    factor=1-alpha+alpha*weights[0]
    p=factor[:,None]*base+alpha[:,None]*(weights[1]*head_probability['static']+weights[2]*head_probability['dynamic'])
    p=(1-global_strength)*p+global_strength*((2/3)*head_probability['static']+(1/3)*head_probability['dynamic'])
    ids=np.arange(len(y));value=np.maximum(p[ids,y],1e-300)
    g=gradient*((1-global_strength)*factor*base[ids,y]/value)[:,None]
    w=np.ones(len(y)) if class_weights is None else np.asarray(class_weights)[y];w=w/w.sum()
    loss=-float(w@np.log(value))
    return loss,g,p
