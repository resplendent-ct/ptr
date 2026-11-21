"""Fixed source-feature gates; no physical IDs, labels or time at inference."""
import numpy as np
def distances(x,centers):return np.maximum(0,(x*x).sum(1)[:,None]+(centers*centers).sum(1)[None,:]-2*x@centers.T)
def fit_gates(x,count):
    chosen=[0]
    while len(chosen)<count:chosen.append(int(distances(x,x[chosen]).min(1).argmax()))
    centers=x[chosen].copy()
    for _ in range(15):
        labels=distances(x,centers).argmin(1)
        update=np.asarray([x[labels==k].mean(0) if np.any(labels==k) else centers[k] for k in range(count)])
        if np.allclose(update,centers,rtol=0,atol=1e-10):break
        centers=update
    nearest=distances(x,centers).min(1);variance=max(float(np.median(nearest)),.1)
    return {'centers':centers.tolist(),'variance':variance,'fit_rows':len(x),'rule':'normalized_source_features_softmax_distance_v1'}
def gates(x,state):
    logits=-distances(x,np.asarray(state['centers']))/(2*state['variance']);logits-=logits.max(1,keepdims=True)
    ex=np.exp(logits);return ex/ex.sum(1,keepdims=True)
def validate_state(state,width):
    centers=np.asarray(state['centers']);v=state['variance']
    if centers.ndim!=2 or centers.shape[1]!=width or centers.shape[0] not in (8,16,24) or not np.isfinite(centers).all() or not np.isfinite(v) or v<=0 or state['rule']!='normalized_source_features_softmax_distance_v1':raise ValueError('invalid source gate state')
