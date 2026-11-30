"""Pointwise source-support guard for a source-trained binary specialist.

The specialist contributes bounded prior-adjusted evidence rather than erasing
an existing posterior. All fitted constants come from the training projection.
No target batches, target statistics, labels, IDs, or mutable inference state.
"""
import math
import numpy as np
import gas_experts


def validate(model):
    cfg=model.meta['gas_support_guard']
    expected={'version','source_prior','source_reference','cutoff_factor','width','shape_strength','odds_weight','evidence_cap','strength','steps','ramp_epochs'}
    if not isinstance(cfg,dict) or set(cfg)!=expected or cfg['version']!=1:
        raise ValueError('Invalid gas support guard schema')
    if not model.meta.get('gas_pair') or not model.meta.get('gas_experts'):
        raise ValueError('Guard requires inherited gas heads')
    for key,lo,hi,strict in [('source_prior',0,1,True),('source_reference',0,1,False),('cutoff_factor',0,1,False),('width',0,1,False),('shape_strength',0,1,False),('odds_weight',0,8,False),('evidence_cap',0,20,False),('strength',0,1,False)]:
        v=cfg[key]
        if type(v) not in (int,float) or not math.isfinite(v) or not lo<=v<=hi or (strict and v in (lo,hi)):
            raise ValueError('Invalid gas support guard numeric state')
    if cfg['source_reference']<=0 or cfg['cutoff_factor']<=0 or cfg['evidence_cap']<=0:
        raise ValueError('Invalid gas support guard support/evidence bound')
    if type(cfg['steps']) is not int or cfg['steps']<0 or type(cfg['ramp_epochs']) is not int or not 1<=cfg['ramp_epochs']<=64:
        raise ValueError('Invalid gas support guard age')
    if not math.isclose(cfg['strength'],min(1.,cfg['steps']/cfg['ramp_epochs']),abs_tol=1e-15):
        raise ValueError('Gas support guard ramp state mismatch')


def initialize(model,x,y,spec):
    if 'gas_support_guard' in model.meta:raise ValueError('Guard already initialized; preserve it on continuation')
    state=model.meta['gas_experts']['toluene_coef'];centers=np.asarray(state['centers'])
    phi=gas_experts.kernel(centers,centers,state['gamma']);np.fill_diagonal(phi,0.)
    cfg=dict(version=1,source_prior=float(np.clip((y==5).mean(),1e-5,1-1e-5)),source_reference=float(np.quantile(phi.max(1),.95)),
             cutoff_factor=spec['cutoff_factor'],width=spec['width'],shape_strength=spec['shape_strength'],odds_weight=spec['odds_weight'],evidence_cap=spec['evidence_cap'],strength=0.,steps=0,ramp_epochs=spec['ramp_epochs'])
    # Guard prior may only be fitted on the same source projection as the heads.
    z=(gas_experts.raw(x,'log')-state['mean'])/state['scale']
    if z.ndim!=2 or z.shape[1]!=centers.shape[1] or y.shape!=(len(z),) or not len(z) or not np.isfinite(z).all():
        raise ValueError('Invalid public source projection for guard initialization')
    model.meta['gas_support_guard']=cfg;validate(model)


def advance(model):
    cfg=model.meta['gas_support_guard'];cfg['steps']+=1
    cfg['strength']=min(1.,cfg['steps']/cfg['ramp_epochs'])


def routing(support,cfg):
    cutoff=cfg['cutoff_factor']*cfg['source_reference']
    weight=(support<cutoff).astype(float) if cfg['width']==0 else np.clip((cutoff-support)/cfg['width'],0.,1.)
    return cfg['strength']*weight


def corrected_binary(base,output,cfg):
    a=np.clip(base[:,5],1e-12,1-1e-12);q=np.clip(output[:,0],1e-5,1-1e-5);prior=cfg['source_prior']
    evidence=np.log(q/(1-q))-math.log(prior/(1-prior))
    evidence=np.clip(evidence,-cfg['evidence_cap'],cfg['evidence_cap'])
    z=np.log(a/(1-a))+cfg['odds_weight']*evidence
    v=1/(1+np.exp(-np.clip(z,-700,700)))
    result=base.copy();other=base[:,:5]/np.maximum(base[:,:5].sum(1,keepdims=True),1e-300)
    result[:,:5]=(1-v[:,None])*other;result[:,5]=v
    return result


def predict(model,x,pair_probability,original,shared=None):
    cfg=model.meta['gas_support_guard']
    if cfg['strength']==0:return original
    states=model.meta['gas_experts'];phi=None if shared is None else shared.get('toluene_coef')
    if phi is None:
        phi=gas_experts.features(x,states['toluene_coef'])
        if shared is not None:shared['toluene_coef']=phi
    alpha=routing(phi.max(1),cfg)
    if not np.any(alpha):return original
    ids=np.flatnonzero(alpha);base=pair_probability[ids]
    shape=gas_experts.features(x[ids],states['shape_coef'])@model.params['shape_coef']
    q=np.maximum(shape,1e-4);q/=q.sum(1,keepdims=True);s=cfg['shape_strength']
    logits=(1-s)*np.log(np.maximum(base,1e-12))+s*np.log(q)
    proposal=np.exp(logits-logits.max(1,keepdims=True));proposal/=proposal.sum(1,keepdims=True)
    proposal=corrected_binary(proposal,phi[ids]@model.params['toluene_coef'],cfg)
    result=original.copy();w=alpha[ids,None];result[ids]=(1-w)*original[ids]+w*proposal
    return result


def source_support(model,x):
    """Leave-one-source-observation-out support, never a target-batch statistic."""
    phi=gas_experts.features(x,model.meta['gas_experts']['toluene_coef'])
    # Exclude exact source-reference matches independent of row order or size.
    phi[phi>1.-1e-12]=0.
    return phi.max(1)
