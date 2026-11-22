"""Source-unit denoising, source-fitted distance, current-input-only inference."""
from common import *
from sklearn.decomposition import PCA
from sklearn.cluster import MiniBatchKMeans
from sklearn.neighbors import NearestNeighbors
import joblib


def parent(key):
    folder={'A':'A-joint-continuation','B':'B-gated','C':'C-conservative'}[key]
    return ROOT/read(ROOT/'output/compensation_v25_20261122'/folder/'comparison.json')['selected_checkpoint']


def features(key,m,x):
    if key=='C':
        from harness_c_v6.features import extra_features
        v=extra_features(x,'condition_sensors',m.meta['condition_state']);return v[:,21:].argmax(1),v[:,:21]
    return np.zeros(len(x),dtype=int),np.sign(x)*np.log1p(abs(x))


def score(key,y,p):
    from selection_rules import nasa_score
    e=p-y;r=dict(rmse=float(np.sqrt(np.mean(e*e))),mae=float(abs(e).mean()))
    if key=='C':r['nasa_score']=nasa_score(p,y)
    return r


def fit_map(x,y,units,dimensions):
    mean=x.mean(0);scale=x.std(0);keep=scale>1e-7;scale[~keep]=1.;z=((x-mean)/scale)[:,keep];dif=[]
    for g in np.unique(units):
        ids=np.flatnonzero(units==g);ids=ids[np.argsort(y[ids])];delta=np.diff(y[ids]);select=(delta>0)&(delta<=20)
        if select.any():dif.append(np.diff(z[ids],axis=0)[select])
    dif=np.concatenate(dif);cov=.5*dif.T@dif/len(dif);e,u=np.linalg.eigh(cov);floor=max(np.median(e)*.1,1e-4);whitener=(u/np.sqrt(np.maximum(e,floor)))@u.T
    noise=z@whitener;n=min(dimensions,noise.shape[1]);pca=PCA(n_components=n,svd_solver='full').fit(noise);matrix=whitener@pca.components_.T
    return dict(mean=mean,scale=scale,index=np.flatnonzero(keep),matrix=matrix),z@matrix


def project(x,state):return ((x-state['mean'])/state['scale'])[:,state['index']]@state['matrix']


def references(z,y,u,res,width,maximum):
    keys,inv=np.unique(np.c_[u,np.floor(y/width).astype(int)],axis=0,return_inverse=True);n=np.bincount(inv);x=np.zeros((len(n),z.shape[1]));target=np.zeros(len(n));residual=np.zeros(len(n))
    np.add.at(x,inv,z);np.add.at(target,inv,y);np.add.at(residual,inv,res);x/=n[:,None];target/=n;residual/=n
    component_count=np.bincount(keys[:,0])[keys[:,0]].astype(float)
    prior=1/np.sqrt(component_count)
    if len(n)>maximum:
        km=MiniBatchKMeans(n_clusters=maximum,random_state=42,n_init=3,batch_size=2048,max_iter=100).fit(x,sample_weight=prior);labels=km.labels_;mass=np.bincount(labels,weights=prior,minlength=maximum);use=mass>0
        means=np.zeros((maximum,z.shape[1]));targets=np.zeros(maximum);residuals=np.zeros(maximum)
        np.add.at(means,labels,prior[:,None]*x);np.add.at(targets,labels,prior*target);np.add.at(residuals,labels,prior*residual)
        x=means[use]/mass[use,None];target=targets[use]/mass[use];residual=residuals[use]/mass[use];prior=mass[use]
    return dict(x=x,target=target,residual=residual,prior=prior)


def posterior(ref,distance,index,temp,prior_power):
    logw=-.5*(distance**2-distance[:,:1]**2)/temp+prior_power*np.log(ref['prior'][index]);logw-=logw.max(1,keepdims=True);w=np.exp(logw);w/=w.sum(1,keepdims=True)
    return np.sum(w*ref['target'][index],1),np.sum(w*ref['residual'][index],1)


def main(key):
    folder=OUT/(key+'-health');folder.mkdir(exist_ok=True);cp=parent(key);m=app.backend(key).load(cp);tr,_,_=dataset(key,'train',m);va,_,_=dataset(key,'validation',m)
    assert tr['group_membership_known'];lt,xt=features(key,m,tr['x']);lv,xv=features(key,m,va['x']);pt=m.predict(tr['x']);pv=m.predict(va['x']);baseline=score(key,va['y'],pv)
    configs=[dict(dim=d,width=w,maximum=c) for d in ([8,16,34] if key=='B' else [8,14]) for w in ([30.,120.] if key=='B' else [20.,40.]) for c in ([512] if key=='B' else [256,512])]
    save(folder/'protocol.json',dict(parent_sha256=sha(cp),configs=configs,fit='Training device/RUL-bin means, noise covariance and compression. Query uses only current numeric inputs.',selection='Repeated development. Parent MAE/RMSE guards plus NASA for C; source-only models are screens, not yet warm continuations.',baseline=baseline))
    results=[]
    for cfg in configs:
        name='-'.join(str(v) for v in cfg.values());dest=folder/name;dest.mkdir(exist_ok=True)
        if (dest/'result.json').exists():results.append(read(dest/'result.json'));continue
        fitted=[];queries=[];started=time.monotonic()
        for group in np.unique(lt):
            mask=lt==group;u=np.unique(tr['groups'][mask],return_inverse=True)[1];state,z=fit_map(xt[mask],tr['y'][mask],u,cfg['dim']);ref=references(z,tr['y'][mask],u,tr['y'][mask]-pt[mask],cfg['width'],cfg['maximum']);index=NearestNeighbors(n_neighbors=min(128,len(ref['x'])),n_jobs=1,algorithm='brute').fit(ref['x']);dist,ix=index.kneighbors(project(xv[lv==group],state));fitted.append(dict(group=int(group),state=state,**ref));queries.append((dist,ix))
        records=[];predictions={}
        for temp in [1.,4.,16.,64.]:
            for power in [0.,1.]:
                direct=np.zeros(len(pv));residual=direct.copy()
                for ref,(dist,ix) in zip(fitted,queries):direct[lv==ref['group']],residual[lv==ref['group']]=posterior(ref,dist,ix,temp,power)
                for mode,delta in [('direct',direct-pv),('residual',residual)]:
                    for cap in ([30.,120.,0.] if key=='B' else [10.,30.,0.]):
                        value=cap*np.tanh(delta/cap) if cap else delta
                        for a in [.1,.25,.5,1.]:
                            pred=np.maximum(0.,pv+a*value);metrics=score(key,va['y'],pred);passed=app.improves(key,metrics,baseline)
                            if key=='B':
                                from selection_rules import short_life_preserved
                                new_ranges=app.policy.regression_ranges(pred,va['y']);old_ranges=app.policy.regression_ranges(pv,va['y']);passed=passed and short_life_preserved(new_ranges,old_ranges,.03) and new_ranges[0]['mae']<=old_ranges[0]['mae']*1.03
                            record=dict(temp=temp,prior_power=power,mode=mode,cap=cap,strength=a,metrics=metrics,passed=passed);records.append(record)
                predictions[f'{temp}-{power}-direct']=direct;predictions[f'{temp}-{power}-residual']=residual
        eligible=[r for r in records if r['passed']];selected=min(eligible,key=lambda r:r['metrics']['mae' if key=='B' else 'rmse']) if eligible else None
        joblib.dump(fitted,dest/'source-state.joblib');np.savez_compressed(dest/'predictions.npz',parent=pv,**predictions);r=dict(config=cfg,selected=selected,scores=records,seconds=time.monotonic()-started,reference_count=sum(len(g['x']) for g in fitted));save(dest/'result.json',r);results.append(r);print(key,name,selected,flush=True)
    save(folder/'comparison.json',dict(baseline=baseline,results=results))

if __name__=='__main__':main(sys.argv[1])
