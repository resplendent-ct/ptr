"""Source-only SAM backbone updates and epoch-level mixed Group DRO.

SAM: Foret et al., ICLR 2021, https://arxiv.org/abs/2010.01412.
Group DRO: Sagawa et al., ICLR 2020, https://arxiv.org/abs/1911.08731.
The DRO variant updates group dual weights once per full source epoch and mixes
25% robust risk with 75% empirical risk. It is an adaptation, not a paper replica.
No validation rows, hidden labels or inference-time metadata enter this module.
"""
import hashlib
import math
import numpy as np

def sam_gradient(params,gradient,evaluate,rho):
    if type(rho) not in (float,int) or not math.isfinite(rho) or not 0<=rho<=.2:
        raise ValueError('Invalid SAM radius')
    if rho==0:return gradient
    norm=math.sqrt(sum(float((g*g).sum()) for g in gradient.values()))
    if not math.isfinite(norm):raise ValueError('Nonfinite first SAM gradient')
    old={k:params[k].copy() for k in gradient}
    try:
        for k,g in gradient.items():params[k]+=rho*g/max(norm,1e-12)
        result=evaluate()
        if any(not np.isfinite(g).all() for g in result.values()):raise ValueError('Nonfinite second SAM gradient')
        return result
    finally:
        # Exact restoration also on exceptions; only the caller's final Adam
        # update may advance inherited parameters, moments or step counters.
        for k,v in old.items():params[k][...]=v

def group_weights(model,data,spec):
    if not data.get('group_membership_known') or data.get('groups') is None:
        raise ValueError('Group DRO requires explicit source physical membership')
    mixture=spec.get('mixture',.25);eta=spec.get('eta',.01)
    if not 0<=mixture<=1 or not 0<=eta<=1:raise ValueError('Invalid Group DRO configuration')
    names,inverse,counts=np.unique(data['groups'],return_inverse=True,return_counts=True)
    # A row-order-independent membership fingerprint, without row IDs.
    partitions=[]
    for i in range(len(names)):
        rows=[hashlib.sha256(x.astype('<f8').tobytes()+np.float64(y).tobytes()).digest()
              for x,y in zip(data['x'][inverse==i],data['y'][inverse==i])]
        partitions.append(hashlib.sha256(b''.join(sorted(rows))).hexdigest())
    # Canonical order depends on membership content, never group names.
    canonical=np.argsort(partitions);rank=np.argsort(canonical)
    partitions=[partitions[i] for i in canonical];counts=counts[canonical];inverse=rank[inverse]
    previous=model.meta.get('group_dro',{})
    resumed=previous.get('partitions')==partitions and previous.get('eta')==eta and previous.get('mixture')==mixture
    q=np.asarray(previous.get('probability'),dtype=float) if resumed and eta else np.full(len(names),1/len(names))
    if q.shape!=(len(names),) or not np.isfinite(q).all() or np.any(q<=0) or not np.isclose(q.sum(),1.):
        raise ValueError('Invalid inherited Group DRO state')
    _,z=model.forward(model.normalized(data['x']))
    if model.meta.get('residual_branch'):
        from residual_branch import features
        z+=features(data['x'],model.meta['residual_branch'])@model.params['residual_w']
    target=(data['y']-model.meta['target_mean'])/model.meta['target_scale']
    loss=(z[:,0]-target)**2
    risk=np.bincount(inverse,weights=loss,minlength=len(names))/counts
    logq=np.log(q)+eta*risk;logq-=logq.max();q=np.exp(np.maximum(logq,-700));q/=q.sum()
    weights=(1-mixture)+mixture*q[inverse]*len(inverse)/counts[inverse]
    assert np.isclose(weights.mean(),1.) and np.isfinite(weights).all()
    model.meta['group_dro']=dict(version=1,optimizer='epoch_exponentiated_gradient' if eta else 'fixed_group_mixture',partitions=partitions,
        probability=q.tolist(),epochs=(previous.get('epochs',0) if resumed else 0)+1,mixture=mixture,eta=eta,
        worst_source_risk=float(risk.max()),mean_source_group_risk=float(risk.mean()))
    return weights
