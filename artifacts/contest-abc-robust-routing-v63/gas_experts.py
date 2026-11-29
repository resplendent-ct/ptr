"""Source-only kernel heads, added at zero fusion to the live parent backbone.

A damped ridge-preconditioned step updates inherited coefficients each epoch.
These heads have their own step counters; backbone Adam is never reset. The
source transform and references persist across rounds. No validation fits.
"""
import hashlib
import numpy as np
from numeric_runtime import array as fixed_array,squared_norms


def raw(x, kind):
    logs=np.log(np.maximum(np.abs(x),1e-6))
    if kind=='log':return logs
    if kind=='shape':
        v=logs.reshape(-1,16,8);return (v[:,:,2:]-v[:,:,:1]).reshape(-1,96)
    raise ValueError('Unknown gas expert features')


def kernel(a,b,gamma,reference_norms=None):
    norms=(b*b).sum(1) if reference_norms is None else reference_norms
    distance=np.maximum((a*a).sum(1)[:,None]+norms[None,:]-2*a@b.T,0.)
    return np.exp(-gamma*distance)


def features(x,state):
    z=(raw(x,state['kind'])-state['mean'])/state['scale']
    return kernel(z,fixed_array(state['centers']),state['gamma'],reference_norms=squared_norms(state['centers']))


def initialize(model,x,y,spec):
    if model.meta.get('gas_experts'):return
    if x.shape[1]!=128 or model.meta['classes']!=['Ethanol','Ethylene','Ammonia','Acetaldehyde','Acetone','Toluene']:
        raise ValueError('Gas expert schema mismatch')
    states={}
    for name,kind,outputs,maximum in [('shape_coef','shape',6,.4),('toluene_coef','log',1,1.)]:
        value=raw(x,kind);mean=value.mean(0);scale=value.std(0);scale[scale<1e-12]=1
        z=(value-mean)/scale
        # Fixed-size source-only reference set; all rows fit the output head.
        if len(z)<=512:centers=z
        else:
            ids=[]
            for label in range(6):
                group=np.flatnonzero(y==label)
                if len(group):ids.extend(group[np.linspace(0,len(group)-1,min(85,len(group)),dtype=int)].tolist())
            centers=z[ids]
        state=dict(version=1,kind=kind,mean=mean.tolist(),scale=scale.tolist(),centers=centers.tolist(),
                   gamma=1./z.shape[1],alpha=spec.get('alpha',1.),steps=0,strength=0.,max_strength=maximum,
                   ramp_epochs=spec.get('ramp_epochs',8),step_size=.5,preserve_strength=False,
                   optimizer='ridge_preconditioned_source_step')
        for group in (model.params,model.first,model.second):group[name]=np.zeros((len(centers),outputs),dtype=np.float64)
        states[name]=state
    model.meta['gas_experts']=states;model.meta['parameter_count']=sum(a.size for a in model.params.values());model.validate()


def validate(states,classes):
    if classes!=['Ethanol','Ethylene','Ammonia','Acetaldehyde','Acetone','Toluene'] or not isinstance(states,dict) or set(states)!={'shape_coef','toluene_coef'}:
        raise ValueError('Invalid gas expert schema')
    shapes={}
    for name,kind,dim,outputs,maximum in [('shape_coef','shape',96,6,.4),('toluene_coef','log',128,1,1.)]:
        state=states[name]
        if state.get('version')!=1 or state.get('kind')!=kind or state.get('optimizer')!='ridge_preconditioned_source_step':raise ValueError('Invalid gas expert state')
        centers=np.asarray(state.get('centers'),dtype=float)
        if centers.ndim!=2 or centers.shape[1]!=dim or not 1<=len(centers)<=512 or not np.isfinite(centers).all():raise ValueError('Invalid expert references')
        for field in ('mean','scale'):
            a=np.asarray(state.get(field),dtype=float)
            if a.shape!=(dim,) or not np.isfinite(a).all() or (field=='scale' and np.any(a<=0)):raise ValueError('Invalid expert scaling')
        for field,lo,hi in [('gamma',0.,1.),('alpha',0.,100.),('step_size',0.,1.)]:
            v=state.get(field)
            if type(v) not in (float,int) or not lo<v<=hi:raise ValueError('Invalid expert optimization')
        if state.get('max_strength')!=maximum or type(state.get('strength')) not in (float,int) or not 0<=state['strength']<=maximum:raise ValueError('Invalid expert fusion')
        if type(state.get('preserve_strength')) is not bool or type(state.get('steps')) is not int or state['steps']<0 or type(state.get('ramp_epochs')) is not int or not 1<=state['ramp_epochs']<=64:raise ValueError('Invalid expert age')
        shapes[name]=(len(centers),outputs)
    return shapes


def fit_epoch(model,x,y):
    digest=hashlib.sha256(x.tobytes()+y.tobytes()).hexdigest()
    cached=getattr(model,'_expert_fit_cache',{})
    total=0.
    for name,state in model.meta['gas_experts'].items():
        key=(name,digest)
        if key not in cached:
            phi=features(x,state);centers=np.asarray(state['centers'])
            gram=phi.T@phi+state['alpha']*kernel(centers,centers,state['gamma'])
            # Positive diagonal safeguards duplicate source references. Fitting
            # is a training-only ridge normal equation, never a validation fit.
            gram.flat[::len(gram)+1]+=1e-8
            target=np.eye(6)[y] if name=='shape_coef' else (y==5).astype(float)[:,None]
            optimum=np.linalg.solve(gram,phi.T@target)
            if not np.isfinite(optimum).all():raise ValueError('Nonfinite source ridge solution')
            cached[key]=(phi,target,optimum)
        phi,target,optimum=cached[key]
        model.params[name]+=state['step_size']*(optimum-model.params[name])
        state['steps']+=1
        if not state['preserve_strength']:state['strength']=state['max_strength']*min(1.,state['steps']/state['ramp_epochs'])
        total+=float(np.mean((phi@model.params[name]-target)**2))
    model._expert_fit_cache=cached
    return total


def predict(model,x,base,shared=None):
    shared={} if shared is None else shared
    result=base.copy()
    for name,state in model.meta['gas_experts'].items():
        strength=state['strength']
        if strength==0:continue
        phi=features(x,state);shared[name]=phi
        output=phi@model.params[name]
        if name=='shape_coef':
            p=np.maximum(output,1e-4);p/=p.sum(1,keepdims=True)
            logits=(1-strength)*np.log(np.maximum(result,1e-12))+strength*np.log(p)
            result=np.exp(logits-logits.max(1,keepdims=True));result/=result.sum(1,keepdims=True)
        else:
            gate=result.argmax(1)==5
            p=np.clip(result[gate,5],1e-12,1-1e-12);q=np.clip(output[gate,0],1e-5,1-1e-5)
            logits=(1-strength)*np.log(p/(1-p))+strength*np.log(q/(1-q));value=1/(1+np.exp(-logits))
            other=result[gate,:5];other=other/np.maximum(other.sum(1,keepdims=True),1e-300)
            result[gate,:5]=(1-value[:,None])*other;result[gate,5]=value
    if model.meta.get("gas_support_guard"):
        from gas_support_guard import predict as guarded_predict
        return guarded_predict(model,x,base,result,shared)
    return result
