"""Source-only, fusion-aware continuation of A, including guarded odds fusion.

The backbone receives gradients through the same probability fusion used at
inference. Source experts use leave-one-label-out ridge predictions and the
pair metric excludes exact source matches. All inherited Adam state survives.
"""
import math
import gas_support_guard
import gas_margin_heads
import numpy as np
import gas_pair
import gas_experts


def ridge_loo(phi, regularizer, target):
    """Exact deleted-observation predictions for a fixed feature map."""
    gram=phi.T@phi+regularizer
    solved=np.linalg.solve(gram,phi.T)
    hat=phi@solved
    leverage=np.diag(hat)
    if np.any(1-leverage<=1e-8):raise ValueError('Unstable leave-one-out leverage')
    return (hat@target-leverage[:,None]*target)/(1-leverage[:,None])


def expert_evidence(model,x,y):
    result={}
    for name,state in model.meta['gas_experts'].items():
        phi=gas_experts.features(x,state);c=np.asarray(state['centers'])
        regularizer=state['alpha']*gas_experts.kernel(c,c,state['gamma'])+1e-8*np.eye(len(c))
        target=np.eye(6)[y] if name=='shape_coef' else (y==5).astype(float)[:,None]
        result[name]=ridge_loo(phi,regularizer,target)
    return result


def fused_loss(logits,y,state,pair_evidence,expert_output,weights=None,*,odds_state=None):
    """Return fused source CE and its exact gradient w.r.t. raw logits.

    Discrete argmax gates are held constant locally, as in inference. Finite
    differences are tested away from gate boundaries and clipping thresholds.
    """
    n=len(logits);base=gas_pair.softmax(logits);p=base.copy();tape=[]
    pair=state['gas_pair']['pair'];s=state['gas_pair']['strength']
    ids=np.flatnonzero(np.isin(p.argmax(1),pair))
    if s and len(ids):
        ix=np.ix_(ids,pair);old=p[ix].copy();mass=old.sum(1,keepdims=True)
        q=gas_pair.softmax(np.log(np.maximum(old,1e-300))+s*pair_evidence[ids])
        p[ix]=mass*q;tape.append(('pair',ix,old,mass,q))
    for name,cfg in state['gas_experts'].items():
        s=cfg['strength']
        if not s:continue
        if name=='shape_coef':
            old=p.copy();q=np.maximum(expert_output[name],1e-4);q=q/q.sum(1,keepdims=True)
            p=gas_pair.softmax((1-s)*np.log(np.maximum(old,1e-12))+s*np.log(q))
            tape.append(('shape',old,p.copy(),s))
        else:
            ids=np.arange(n) if odds_state is not None else np.flatnonzero(p.argmax(1)==5);old=p[ids].copy()
            a=np.clip(old[:,5],1e-12,1-1e-12);q=np.clip(expert_output[name][ids,0],1e-5,1-1e-5)
            factor=1-s
            if odds_state is None:
                z=factor*np.log(a/(1-a))+s*np.log(q/(1-q))
            else:
                factor=1.;prior=odds_state['source_prior'];cap=odds_state['evidence_cap']
                evidence=np.clip(np.log(q/(1-q))-math.log(prior/(1-prior)),-cap,cap)
                z=np.log(a/(1-a))+odds_state['odds_weight']*evidence
            v=1/(1+np.exp(-np.clip(z,-700,700)))
            mass=old[:,:5].sum(1,keepdims=True);r=old[:,:5]/mass
            p[ids,:5]=(1-v[:,None])*r;p[ids,5]=v
            tape.append(('toluene',ids,old,a,v,mass,r,factor))
    weight=np.ones(n) if weights is None else np.asarray(weights)[y]
    weight=weight/weight.sum();value=p[np.arange(n),y]
    loss=-float(weight@np.log(np.maximum(value,1e-300)))
    g=np.zeros_like(p);g[np.arange(n),y]=-weight/np.maximum(value,1e-300)
    for op in reversed(tape):
        if op[0]=='toluene':
            _,ids,old,a,v,mass,r,factor=op;u=g[ids].copy();mean=(u[:,:5]*r).sum(1)
            g[ids,:5]=(1-v[:,None])/mass*(u[:,:5]-mean[:,None])
            g[ids,5]=(u[:,5]-mean)*factor*v*(1-v)/(a*(1-a))
            g[ids,5]*=(old[:,5]>1e-12)&(old[:,5]<1-1e-12)
        elif op[0]=='shape':
            _,old,out,s=op;delta=out*(g-(g*out).sum(1,keepdims=True))
            g=(1-s)*delta/np.maximum(old,1e-12);g*=old>1e-12
        else:
            _,ix,old,mass,q=op;u=g[ix].copy();mean=(u*q).sum(1,keepdims=True)
            g[ix]=mean+mass*q*(u-mean)/np.maximum(old,1e-300)
    gradient=base*(g-(g*base).sum(1,keepdims=True))
    if not np.isfinite(loss) or not np.isfinite(gradient).all():raise ValueError('Nonfinite fusion objective')
    return loss,gradient,p


def guarded_loss(logits,y,state,pair_evidence,expert_output,support,weights=None):
    """Exact mixture CE gradient; source experts use deleted-label evidence."""
    cfg=state['gas_support_guard'];alpha=gas_support_guard.routing(support,cfg)
    loss,g,p=fused_loss(logits,y,state,pair_evidence,expert_output,weights)
    if not np.any(alpha):return loss,g,p
    branch=dict(state,gas_experts={k:dict(v) for k,v in state['gas_experts'].items()})
    branch['gas_experts']['shape_coef']['strength']=cfg['shape_strength']
    branch['gas_experts']['toluene_coef']['strength']=1.
    _,h,q=fused_loss(logits,y,branch,pair_evidence,expert_output,weights,odds_state=cfg)
    result=(1-alpha[:,None])*p+alpha[:,None]*q
    ids=np.arange(len(y));value=np.maximum(result[ids,y],1e-300)
    gradient=((1-alpha)*p[ids,y]/value)[:,None]*g+(alpha*q[ids,y]/value)[:,None]*h
    w=np.ones(len(y)) if weights is None else np.asarray(weights)[y];w=w/w.sum()
    loss=-float(w@np.log(value))
    if not np.isfinite(loss) or not np.isfinite(gradient).all():raise ValueError('Nonfinite guarded fusion loss')
    return loss,gradient,result


def fit_epoch(model,x,y,experts,*,training_seed,teacher=None,anchor=0.,class_weights=None,guard_support=None,hold_ramps=False,advance_ramp_branches=()):
    from gas_source_views import ramp_snapshot,restore_ramps
    fixed_ramps=ramp_snapshot(model,advance_ramp_branches) if hold_ramps else None
    if anchor<0 or not math.isfinite(anchor):raise ValueError('Invalid anchor')
    if teacher is not None and (teacher.shape!=(len(x),6) or not np.isfinite(teacher).all()):raise ValueError('Invalid source teacher')
    if model.meta.get('gas_support_guard'):
        if guard_support is None:guard_support=gas_support_guard.source_support(model,x)
        if guard_support.shape!=(len(x),) or not np.isfinite(guard_support).all():raise ValueError('Invalid source support')
    if model.meta.get('gas_margin_heads'):
        margin_probability=gas_margin_heads.probabilities(model,x);margin_alpha=gas_margin_heads.routing(model,guard_support)
    if model.meta.get('gas_conditional_drift'):
        import gas_conditional_drift
        drift_labels=gas_conditional_drift.labels(model,x)
    if model.meta.get('gas_ethylene_drift'):
        import gas_ethylene_drift
        ethylene_labels=gas_ethylene_drift.labels(model,x)
    z=model.normalized(x);epoch=model.meta['epochs']
    rng=np.random.default_rng(np.random.SeedSequence([training_seed,epoch]));order=rng.permutation(len(x))
    evidence=np.concatenate([gas_pair.scores(gas_pair.shape(x[i:i+64]),model,exclude_matches=True) for i in range(0,len(x),64)])
    total=0.;ce_total=0.;anchor_total=0.
    for start in range(0,len(x),model.meta['batch_size']):
        ids=order[start:start+model.meta['batch_size']];h,logits=model.forward(z[ids])
        if model.meta.get('gas_support_guard'):
            loss,delta,predicted=guarded_loss(logits,y[ids],model.meta,evidence[ids],{k:v[ids] for k,v in experts.items()},guard_support[ids],class_weights)
        else:
            loss,delta,predicted=fused_loss(logits,y[ids],model.meta,evidence[ids],{k:v[ids] for k,v in experts.items()},class_weights)
        if model.meta.get('gas_margin_heads'):
            loss,delta,predicted=gas_margin_heads.mixture_loss(delta,predicted,y[ids],margin_alpha[ids],{k:v[ids] for k,v in margin_probability.items()},model.meta['gas_margin_heads']['weights'],class_weights,global_strength=model.meta['gas_margin_heads'].get('global_adaptation',{}).get('strength',0.))
        if model.meta.get('gas_conditional_drift'):
            zero=np.zeros(len(ids),dtype=int)
            if model.meta.get('gas_support_guard'):
                _,g0,p0=guarded_loss(logits,zero,model.meta,evidence[ids],{k:v[ids] for k,v in experts.items()},guard_support[ids])
            else:
                _,g0,p0=fused_loss(logits,zero,model.meta,evidence[ids],{k:v[ids] for k,v in experts.items()})
            if model.meta.get('gas_margin_heads'):
                _,g0,p0=gas_margin_heads.mixture_loss(g0,p0,zero,margin_alpha[ids],{k:v[ids] for k,v in margin_probability.items()},model.meta['gas_margin_heads']['weights'],global_strength=model.meta['gas_margin_heads'].get('global_adaptation',{}).get('strength',0.))
            if class_weights is not None:
                w=np.asarray(class_weights)[y[ids]];g0*= (w/w.mean())[:,None]
            if model.meta.get('gas_ethylene_drift'):
                three=np.full(len(ids),3,dtype=int)
                if model.meta.get('gas_support_guard'):
                    _,g3,p3=guarded_loss(logits,three,model.meta,evidence[ids],{k:v[ids] for k,v in experts.items()},guard_support[ids])
                else:
                    _,g3,p3=fused_loss(logits,three,model.meta,evidence[ids],{k:v[ids] for k,v in experts.items()})
                if model.meta.get('gas_margin_heads'):
                    _,g3,p3=gas_margin_heads.mixture_loss(g3,p3,three,margin_alpha[ids],{k:v[ids] for k,v in margin_probability.items()},model.meta['gas_margin_heads']['weights'],global_strength=model.meta['gas_margin_heads'].get('global_adaptation',{}).get('strength',0.))
                if class_weights is not None:g3*=(w/w.mean())[:,None]
                _,g3,_=gas_conditional_drift.transfer_loss(predicted,g3,g0,three,drift_labels[ids],model.meta['gas_conditional_drift']['strength'])
            loss,delta,predicted=gas_conditional_drift.transfer_loss(predicted,delta,g0,y[ids],drift_labels[ids],model.meta['gas_conditional_drift']['strength'],class_weights)
            if model.meta.get('gas_ethylene_drift'):
                loss,delta,predicted=gas_conditional_drift.transfer_loss(predicted,delta,g3,y[ids],ethylene_labels[ids],model.meta['gas_ethylene_drift']['strength'],class_weights,3,1)
        ce_total+=loss*len(ids)
        if anchor:
            if teacher is None:raise ValueError('Source teacher required')
            p=gas_pair.softmax(logits);q=teacher[ids]
            kl=anchor*float(np.sum(q*(np.log(np.maximum(q,1e-300))-np.log(np.maximum(p,1e-300)))))/len(ids)
            loss+=kl;delta+=anchor*(p-q)/len(ids);anchor_total+=kl*len(ids)
        hd=(delta@model.params['w2'].T)*(1-h*h)
        gradients=dict(w1=z[ids].T@hd,b1=hd.sum(0),w2=h.T@delta,b2=delta.sum(0))
        norm=math.sqrt(sum(float(np.square(g).sum()) for g in gradients.values()))
        if not math.isfinite(norm):raise ValueError('Nonfinite gradients')
        model.meta['steps']+=1;t=model.meta['steps']
        for k,g in gradients.items():
            g=g*min(1.,5/max(norm,1e-12));model.first[k]=.9*model.first[k]+.1*g;model.second[k]=.999*model.second[k]+.001*g*g
            model.params[k]-=model.meta['learning_rate']*(model.first[k]/(1-.9**t))/(np.sqrt(model.second[k]/(1-.999**t))+1e-8)
        total+=loss*len(ids)
    pair=gas_pair.fit_epoch(model,x,y);expert=gas_experts.fit_epoch(model,x,y)
    margin_loss=0.
    if model.meta.get('gas_margin_heads'):margin_loss,_=gas_margin_heads.fit_epoch(model,x,y)
    if model.meta.get('gas_support_guard'):gas_support_guard.advance(model)
    if model.meta.get('gas_conditional_drift'):gas_conditional_drift.advance(model)
    if model.meta.get('gas_ethylene_drift'):gas_ethylene_drift.advance(model)
    if model.meta.get('source_gas_pairs'):
        from source_gas_pairs import advance
        advance(model)
    if fixed_ramps is not None:restore_ramps(model,fixed_ramps)
    if model.meta.get('a_source_distribution'):
        from a_source_distribution import advance
        advance(model,x,y)
    if model.meta.get('a_source_residual'):
        from a_source_residual import advance
        advance(model,x,y)
    model.meta['epochs']+=1;model.validate()
    return total/len(x)+pair+expert+margin_loss,dict(margin_hinge=margin_loss,fused_ce=ce_total/len(x),anchor_kl=anchor_total/len(x),pair_loss=pair,expert_loss=expert)
