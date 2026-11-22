"""Numerical source-neighborhood noise model with no physical grouping."""
from c_anonymous_prototypes import *


def fit_local(x,y,dimensions,neighbors):
    mean=x.mean(0);scale=x.std(0);keep=scale>1e-7;scale[~keep]=1.;z=((x-mean)/scale)[:,keep];context=np.c_[z,y/20.];index=NearestNeighbors(n_neighbors=neighbors+1,n_jobs=1).fit(context);ix=index.kneighbors(context,return_distance=False)[:,1:];dif=(z[:,None]-z[ix]).reshape(-1,z.shape[1]);cov=.5*dif.T@dif/len(dif);e,u=np.linalg.eigh(cov);floor=max(np.median(e)*.1,1e-4);whitener=(u/np.sqrt(np.maximum(e,floor)))@u.T;n=min(dimensions,z.shape[1]);pca=PCA(n_components=n,svd_solver='full').fit(z@whitener);matrix=whitener@pca.components_.T
    return dict(mean=mean,scale=scale,index=np.flatnonzero(keep),matrix=matrix),z@matrix


def main():
    folder=OUT/'C-local-noise';folder.mkdir(exist_ok=True);m=app.backend('C').load(parent('C'));tr,_,_=dataset('C','train',m);va,_,_=dataset('C','validation',m);lt,xt=features('C',m,tr['x']);lv,xv=features('C',m,va['x']);pt=m.predict(tr['x']);pv=m.predict(va['x']);base=score('C',va['y'],pv);results=[]
    configs=[dict(dim=8,maximum=512,neighbors=n,target_scale=t) for n in [3,15] for t in [10.,30.]]
    save(folder/'protocol.json',dict(configs=configs,baseline=base,fit='Noise covariance of source-only nearby feature/RUL observations. These are numerical neighbors, not inferred devices. No IDs or sequences.',guard='RMSE improves, MAE/NASA nonregression.'))
    for cfg in configs:
        name='-'.join(str(v) for v in cfg.values());dest=folder/name;dest.mkdir(exist_ok=True)
        if (dest/'result.json').exists():results.append(read(dest/'result.json'));continue
        fitted=[];queries=[]
        for group in range(6):
            mask=lt==group;state,z=fit_local(xt[mask],tr['y'][mask],cfg['dim'],cfg['neighbors']);ref=cluster_reference(z,tr['y'][mask],tr['y'][mask]-pt[mask],cfg['maximum'],cfg['target_scale']);index=NearestNeighbors(n_neighbors=128,n_jobs=1,algorithm='brute').fit(ref['x']);dist,ix=index.kneighbors(project(xv[lv==group],state));fitted.append(dict(group=group,state=state,**ref));queries.append((dist,ix))
        scores=[];predictions={}
        for temp in [1.,4.,16.,64.]:
            for power in [0.,1.]:
                direct=np.zeros(len(pv));residual=direct.copy()
                for ref,(dist,ix) in zip(fitted,queries):direct[lv==ref['group']],residual[lv==ref['group']]=posterior(ref,dist,ix,temp,power)
                for mode,delta in [('direct',direct-pv),('residual',residual)]:
                    for positive in [.25,.5,1.]:
                        change=30*np.tanh(delta/30);change=np.where(change>0,change*positive,change)
                        for strength in [.25,.5,1.]:
                            p=np.maximum(0,pv+strength*change);s=score('C',va['y'],p);scores.append(dict(temp=temp,prior_power=power,mode=mode,positive=positive,strength=strength,metrics=s,passed=app.improves('C',s,base)))
                predictions[f'{temp}-{power}-direct']=direct;predictions[f'{temp}-{power}-residual']=residual
        good=[r for r in scores if r['passed']];selected=min(good,key=lambda r:r['metrics']['rmse']) if good else None;row=dict(config=cfg,scores=scores,selected=selected,reference_count=sum(len(r['x']) for r in fitted));save(dest/'result.json',row);joblib.dump(fitted,dest/'source-state.joblib');np.savez_compressed(dest/'predictions.npz',parent=pv,**predictions);results.append(row);print(name,selected,flush=True)
    save(folder/'comparison.json',dict(baseline=base,results=results))


if __name__=='__main__':main()
