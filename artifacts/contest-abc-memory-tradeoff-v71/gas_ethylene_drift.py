"""Student residual likelihood repairs high-confidence ethylene confusion."""
import numpy as np
from numeric_runtime import array as fixed_array
from gas_conditional_drift import raw,validate,transfer
NAME='ethylene_cond_coef'


def transform(x,state):
    signal,condition=raw(x)
    return (signal-state['signal_mean'])/state['signal_scale'],np.c_[np.clip((condition-state['condition_mean'])/state['condition_scale'],-10.,10.),np.ones(len(x))]


def initialize(model,x,y,spec):
    if model.meta.get('gas_ethylene_drift'):raise ValueError('Ethylene drift already initialized')
    if not model.meta.get('gas_conditional_drift') or any((y==c).sum()<8 for c in range(6)):raise ValueError('Ethylene drift requires all source classes and preceding drift head')
    s,c=raw(x);sm=s.mean(0);ss=s.std(0);ss[ss<1e-10]=1.;cm=c.mean(0);cs=c.std(0);cs[cs<1e-10]=1.
    state=dict(version=1,signal_mean=sm.tolist(),signal_scale=ss.tolist(),condition_mean=cm.tolist(),condition_scale=cs.tolist(),steps=0,ramp_epochs=8,strength=0.,maximum=spec.get('strength',.7),fit_rows=len(y),whitener=[],logdet=[],minimum_log_odds=float(np.log(3.)))
    z,q=transform(x,state);coefs=[]
    for cls in range(6):
        use=y==cls;qi=q[use];zi=z[use];penalty=np.eye(q.shape[1]);penalty[-1,-1]=0.;coef=np.linalg.solve(qi.T@qi+penalty,qi.T@zi);r=zi-qi@coef;cov=r.T@r/len(r);cov=.9*cov+.1*np.trace(cov)/len(cov)*np.eye(len(cov));e,u=np.linalg.eigh(cov);e=np.maximum(e,1e-6)
        state['whitener'].append((u/np.sqrt(e)).tolist());state['logdet'].append(float(np.log(e).sum()));coefs.append(coef)
    model.meta['gas_ethylene_drift']=state;model.params[NAME]=np.asarray(coefs)
    model.first[NAME]=np.zeros_like(model.params[NAME]);model.second[NAME]=np.zeros_like(model.params[NAME]);model.meta['parameter_count']=sum(v.size for v in model.params.values());model.validate()


def labels(model,x):
    state=model.meta['gas_ethylene_drift'];z,q=transform(x,state);out=[]
    for cls in range(6):
        residual=(z-q@model.params[NAME][cls])@fixed_array(state['whitener'][cls]);dist=np.square(residual).sum(1)
        out.append(-.5*(142.*np.log1p(dist/30.)+state['logdet'][cls]))
    s=np.stack(out,1);choice=s.argmax(1);choice[(choice==1)&(s[:,1]-s[:,3]<state['minimum_log_odds'])]=3
    return choice


def predict(model,x,base):
    a=model.meta['gas_ethylene_drift']['strength']
    if not a:return base
    ids=np.flatnonzero(base.argmax(1)==3)
    if not len(ids):return base
    result=base.copy()
    result[ids]=transfer(base[ids],labels(model,x[ids]),a,3,1)[0]
    return result


def advance(model):
    s=model.meta['gas_ethylene_drift'];s['steps']+=1;s['strength']=s['maximum']*min(1.,s['steps']/s['ramp_epochs'])
