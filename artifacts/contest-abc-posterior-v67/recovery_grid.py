"""Same ordered risk grid and guards, evaluated in bounded numeric blocks."""
import numpy as np


def choose(calibrated,anchors,mask,target,configurations,before,ranges,postprocess=None):
    parent=next((r for r in ranges if r['lower']==0),None)
    short=(target>=0)&(target<=30);short_count=int(short.sum())
    best=None;chosen=None;chosen_anchor=None;prediction=None;feasible=0
    # Bound temporary matrices to about 8 MiB each, independently of row count.
    block=max(1,min(64,1024*1024//max(1,len(target))))
    for anchor_name,anchor in anchors:
        options=[c for c in configurations if c is not None or anchor_name is None]
        for start in range(0,len(options),block):
            part=options[start:start+block]
            lo=np.array([c['low'] if c else -np.inf for c in part])[:,None]
            hi=np.array([c['high'] if c else -np.inf for c in part])[:,None]
            fraction=np.array([c['fraction'] if c else 0. for c in part])[:,None]
            q=np.where(mask[None,:]&(anchor[None,:]<=lo)&(calibrated[None,:]<=hi),
                       anchor[None,:]+fraction*(calibrated-anchor)[None,:],calibrated[None,:])
            measured=q if postprocess is None else postprocess(q)
            error=measured-target[None,:]
            mae=np.mean(abs(error),axis=1);rmse=np.sqrt(np.mean(error**2,axis=1))
            allowed=(mae<before['mae']-.001)&(rmse<=before['rmse']+1e-9)
            if short_count:
                if parent is None or parent['samples']!=short_count:allowed[:]=False
                else:
                    e=np.ascontiguousarray(error[:,short])
                    allowed&=(np.sqrt(np.mean(e**2,axis=1))<=parent['rmse']*1.03+1e-9)&(np.mean(abs(e),axis=1)<=parent['mae']*1.03+1e-9)
            elif parent is not None:allowed[:]=False
            feasible+=int(allowed.sum())
            ids=np.flatnonzero(allowed)
            if len(ids):
                i=int(ids[np.argmin(mae[ids])])
                if best is None or mae[i]<best['mae']:
                    best=dict(rmse=float(rmse[i]),mae=float(mae[i]));chosen=part[i];chosen_anchor=anchor_name;prediction=q[i].copy()
    return best,chosen,chosen_anchor,prediction,feasible
