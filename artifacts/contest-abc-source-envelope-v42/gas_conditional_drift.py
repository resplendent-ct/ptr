"""Source-only class-conditional drift likelihoods for ethanol/acetaldehyde."""
import math
import numpy as np
from numeric_runtime import array as fixed_array
NAME='drift_cond_coef'


def raw(x):
    q=x.reshape(-1,16,8);logs=np.log(np.maximum(abs(q),1e-6));dynamic=logs[:,:,2:].reshape(-1,16,2,3);dynamic-=dynamic.mean(3,keepdims=True)
    signal=np.c_[dynamic.reshape(-1,96),logs[:,:,1]-logs[:,:,1].mean(1,keepdims=True)]
    baseline=np.clip(logs[:,:,0]-np.log(np.maximum(abs(q[:,:,1]-1),1e-4)),0.,20.)
    condition=np.c_[baseline,logs[:,:,1].mean(1)]
    return signal,condition


def transform(x,state):
    s,c=raw(x);return (s-state['signal_mean'])/state['signal_scale'],np.c_[(c-state['condition_mean'])/state['condition_scale'],np.ones(len(x))]


def initialize(model,x,y,spec):
    if model.meta.get('gas_conditional_drift'):raise ValueError('Conditional drift already initialized')
    if model.meta['classes']!=['Ethanol','Ethylene','Ammonia','Acetaldehyde','Acetone','Toluene'] or any((y==c).sum()<8 for c in range(6)):raise ValueError('Conditional drift needs all source classes')
    s,c=raw(x);sm=s.mean(0);ss=s.std(0);ss[ss<1e-10]=1.;cm=c.mean(0);cs=c.std(0);cs[cs<1e-10]=1.
    state=dict(version=1,signal_mean=sm.tolist(),signal_scale=ss.tolist(),condition_mean=cm.tolist(),condition_scale=cs.tolist(),steps=0,ramp_epochs=8,strength=0.,maximum=spec.get('strength',.9),fit_rows=len(y),whitener=[],logdet=[],minimum_log_odds=spec.get('minimum_log_odds',0.))
    z,q=transform(x,state);coefs=[]
    for cls in range(6):
        use=y==cls;qi=q[use];zi=z[use];penalty=np.eye(q.shape[1]);penalty[-1,-1]=0.;coef=np.linalg.solve(qi.T@qi+penalty,qi.T@zi);r=zi-qi@coef;cov=r.T@r/len(r);cov=.5*cov+.5*np.trace(cov)/len(cov)*np.eye(len(cov));e,u=np.linalg.eigh(cov)
        state['whitener'].append((u/np.sqrt(np.maximum(e,1e-6))).tolist());state['logdet'].append(float(np.log(np.maximum(e,1e-6)).sum()));coefs.append(coef)
    model.meta['gas_conditional_drift']=state;model.params[NAME]=np.asarray(coefs);model.first[NAME]=np.zeros_like(model.params[NAME]);model.second[NAME]=np.zeros_like(model.params[NAME]);model.meta['parameter_count']=sum(v.size for v in model.params.values());model.validate()


def validate(state):
    fields={'version','signal_mean','signal_scale','condition_mean','condition_scale','steps','ramp_epochs','strength','maximum','fit_rows','whitener','logdet','minimum_log_odds'}
    if not isinstance(state,dict) or set(state)!=fields or state['version']!=1:raise ValueError('Invalid conditional drift schema')
    for key,shape in [('signal_mean',(112,)),('signal_scale',(112,)),('condition_mean',(17,)),('condition_scale',(17,)),('whitener',(6,112,112)),('logdet',(6,))]:
        a=np.asarray(state[key],dtype=float)
        if a.shape!=shape or not np.isfinite(a).all() or (key.endswith('_scale') and np.any(a<=0)):raise ValueError('Invalid conditional drift statistics')
    if any(type(state[k]) is not int or state[k]<0 for k in ['steps','ramp_epochs','fit_rows']) or not 1<=state['ramp_epochs']<=64 or state['fit_rows']<48:raise ValueError('Invalid conditional drift age')
    if type(state['maximum']) not in (float,int) or not 0<state['maximum']<=.95 or not math.isclose(state['strength'],state['maximum']*min(1.,state['steps']/state['ramp_epochs']),abs_tol=1e-12):raise ValueError('Invalid conditional drift strength')
    if type(state['minimum_log_odds']) not in (int,float) or not math.isfinite(state['minimum_log_odds']) or not 0<=state['minimum_log_odds']<=1000:raise ValueError('Invalid conditional evidence threshold')
    return (6,18,112)


def scores(model,x):
    state=model.meta['gas_conditional_drift'];z,q=transform(x,state);out=[]
    for cls in range(6):
        residual=(z-q@model.params[NAME][cls])@fixed_array(state['whitener'][cls]);out.append(-.5*(np.square(residual).sum(1)+state['logdet'][cls]))
    return np.stack(out,1)


def transfer(base,labels,strength,source=0,target=3):
    mask=(base.argmax(1)==source)&(labels==target);p=base.copy();mass=strength*base[mask,source];p[mask,source]-=mass;p[mask,target]+=mass
    return p,mask


def predict(model,x,base):
    a=model.meta['gas_conditional_drift']['strength']
    if not a:return base
    ids=np.flatnonzero(base.argmax(1)==0)
    if not len(ids):return base
    result=base.copy()
    result[ids]=transfer(base[ids],labels(model,x[ids]),a,0,3)[0]
    return result


def labels(model,x):
    s=scores(model,x);choice=s.argmax(1);choice[(choice==3)&(s[:,3]-s[:,0]<model.meta['gas_conditional_drift']['minimum_log_odds'])]=0
    return choice


def advance(model):
    state=model.meta['gas_conditional_drift'];state['steps']+=1;state['strength']=state['maximum']*min(1.,state['steps']/state['ramp_epochs'])


def transfer_loss(base,gradient,zero_gradient,y,labels,strength,class_weights=None,source=0,target=3):
    p,mask=transfer(base,labels,strength,source,target);n=len(y);ids=np.arange(n);g=gradient.copy();use=mask&(y==target);value=np.maximum(p[ids,y],1e-300)
    # zero_gradient has the SAME sample weights as gradient, but target class 0.
    g[use]=(base[use,target]/value[use])[:,None]*gradient[use]+(strength*base[use,source]/value[use])[:,None]*zero_gradient[use]
    w=np.ones(n) if class_weights is None else np.asarray(class_weights)[y];w=w/w.sum();loss=-float(w@np.log(value))
    return loss,g,p
