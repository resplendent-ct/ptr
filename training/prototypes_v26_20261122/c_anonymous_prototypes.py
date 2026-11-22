"""Denoised source prototypes without device identity or sequence."""
from health_prototypes import *


def fit_map_anonymous(x,y,dimensions,width):
    mean=x.mean(0);scale=x.std(0);keep=scale>1e-7;scale[~keep]=1.;z=((x-mean)/scale)[:,keep];bins=np.floor(y/width).astype(int);count=np.bincount(bins);means=np.zeros((len(count),z.shape[1]));np.add.at(means,bins,z);means/=np.maximum(count,1)[:,None];noise=z-means[bins]
    cov=noise.T@noise/len(noise);e,u=np.linalg.eigh(cov);floor=max(np.median(e)*.1,1e-4);whitener=(u/np.sqrt(np.maximum(e,floor)))@u.T
    n=min(dimensions,z.shape[1]);pca=PCA(n_components=n,svd_solver='full').fit(z@whitener);matrix=whitener@pca.components_.T
    return dict(mean=mean,scale=scale,index=np.flatnonzero(keep),matrix=matrix),z@matrix


def cluster_reference(z,y,res,maximum,target_scale):
    context=np.c_[z,y/target_scale];km=MiniBatchKMeans(n_clusters=maximum,random_state=42,n_init=3,batch_size=2048,max_iter=100).fit(context);labels=km.labels_;mass=np.bincount(labels,minlength=maximum);use=mass>0
    means=np.zeros((maximum,z.shape[1]));targets=np.zeros(maximum);residuals=np.zeros(maximum);np.add.at(means,labels,z);np.add.at(targets,labels,y);np.add.at(residuals,labels,res)
    return dict(x=means[use]/mass[use,None],target=targets[use]/mass[use],residual=residuals[use]/mass[use],prior=mass[use].astype(float))


def main():
    folder=OUT/'C-anonymous';folder.mkdir(exist_ok=True);m=app.backend('C').load(parent('C'));tr,_,_=dataset('C','train',m);va,_,_=dataset('C','validation',m);lt,xt=features('C',m,tr['x']);lv,xv=features('C',m,va['x']);pt=m.predict(tr['x']);pv=m.predict(va['x']);base=score('C',va['y'],pv);results=[]
    configs=[dict(dim=d,maximum=n,target_scale=t) for d in [8,14] for n in [256,512] for t in [10.,30.]]
    save(folder/'protocol.json',dict(configs=configs,baseline=base,fit='Only source numeric inputs and labels. Noise covariance uses source RUL bins; prototypes cluster source inputs plus source RUL. No unit IDs, query population statistics, or history.',guard='RMSE improves; MAE and NASA cannot increase.'))
    for cfg in configs:
        name='-'.join(str(v) for v in cfg.values());dest=folder/name;dest.mkdir(exist_ok=True)
        if (dest/'result.json').exists():results.append(read(dest/'result.json'));continue
        fitted=[];queries=[]
        for group in range(6):
            mask=lt==group;state,z=fit_map_anonymous(xt[mask],tr['y'][mask],cfg['dim'],10.);ref=cluster_reference(z,tr['y'][mask],tr['y'][mask]-pt[mask],cfg['maximum'],cfg['target_scale']);index=NearestNeighbors(n_neighbors=min(128,len(ref['x'])),n_jobs=1,algorithm='brute').fit(ref['x']);dist,ix=index.kneighbors(project(xv[lv==group],state));fitted.append(dict(group=group,state=state,**ref));queries.append((dist,ix))
        scores=[];predictions={}
        for temp in [.25,1.,4.,16.]:
            for power in [0.,1.]:
                direct=np.zeros(len(pv));residual=direct.copy()
                for ref,(dist,ix) in zip(fitted,queries):direct[lv==ref['group']],residual[lv==ref['group']]=posterior(ref,dist,ix,temp,power)
                for mode,delta in [('direct',direct-pv),('residual',residual)]:
                    for cap in [10.,30.,0.]:
                        change=cap*np.tanh(delta/cap) if cap else delta
                        for strength in [.25,.5,1.]:
                            p=np.maximum(0.,pv+strength*change);s=score('C',va['y'],p);scores.append(dict(temp=temp,prior_power=power,mode=mode,cap=cap,strength=strength,metrics=s,passed=app.improves('C',s,base)))
                predictions[f'{temp}-{power}-direct']=direct;predictions[f'{temp}-{power}-residual']=residual
        good=[r for r in scores if r['passed']];selected=min(good,key=lambda r:r['metrics']['rmse']) if good else None;row=dict(config=cfg,scores=scores,selected=selected,reference_count=sum(len(r['x']) for r in fitted));save(dest/'result.json',row);joblib.dump(fitted,dest/'source-state.joblib');np.savez_compressed(dest/'predictions.npz',parent=pv,**predictions);results.append(row);print(name,selected,flush=True)
    save(folder/'comparison.json',dict(baseline=base,results=results))


if __name__=='__main__':main()
