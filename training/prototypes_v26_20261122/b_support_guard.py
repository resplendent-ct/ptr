"""Source density calibrates a conservative fallback for unsupported inputs."""
from health_prototypes import *
from sklearn.preprocessing import StandardScaler
from sklearn.covariance import LedoitWolf
from sklearn.neighbors import NearestNeighbors


def main():
    folder=OUT/'B-support';folder.mkdir(exist_ok=True);m=app.backend('B').load(parent('B'));tr,_,_=dataset('B','train',m);va,_,_=dataset('B','validation',m);pv=m.predict(va['x']);old=app.policy.regression_ranges(pv,va['y']);basepred=np.load(OUT/'B-shortlife/120.0-all-7/predictions.npz')['baseline'];base=score('B',va['y'],basepred);results=[]
    save(folder/'protocol.json',dict(fit='Source-only density and source tail lifetime prior. Query gates use current numerical support score, never IDs, actual query life, or other queries.',baseline=base,views=['all','true_log','ratios','frequency'],density=['mahalanobis','nearest']))
    for view in ['all','true_log','ratios','frequency']:
        def features(x):
            if view=='all':return m.normalized(x)
            if view=='ratios':return m.normalized(x)[:,68:]
            if view=='frequency':return x[:,[4,21,14,31,15,32]]
            return np.sign(x)*np.log(np.maximum(abs(x),1e-12))
        sc=StandardScaler().fit(features(tr['x']));x=np.clip(sc.transform(features(tr['x'])),-20,20);xv=np.clip(sc.transform(features(va['x'])),-20,20)
        for density in ['mahalanobis','nearest']:
            name=view+'-'+density;dest=folder/name;dest.mkdir(exist_ok=True)
            if density=='mahalanobis':
                est=LedoitWolf().fit(x);dt=est.mahalanobis(x);dv=est.mahalanobis(xv)
            else:
                est=NearestNeighbors(n_neighbors=2,n_jobs=1).fit(x);dt=est.kneighbors(x)[0][:,1];dv=est.kneighbors(xv,n_neighbors=1)[0][:,0]
            scores=[]
            for quantile in [.9,.95,.99,.999]:
                threshold=float(np.quantile(dt,quantile));tail=tr['y'][dt>=threshold]
                for q in [.25,.5,.9]:
                    prior=float(np.quantile(tail,q));gate=np.clip((dv-threshold)/max(threshold,.001),0,1)
                    for strength in [.25,.5,1.]:
                        p=np.maximum(0.,basepred+strength*gate*np.minimum(0.,prior-basepred));s=score('B',va['y'],p);r=app.policy.regression_ranges(p,va['y']);passed=app.improves('B',s,base) and r[0]['mae']<=old[0]['mae']*1.03 and r[0]['rmse']<=old[0]['rmse']*1.03;scores.append(dict(quantile=quantile,threshold=threshold,prior_quantile=q,prior=prior,strength=strength,metrics=s,passed=passed))
            good=[r for r in scores if r['passed']];selected=min(good,key=lambda r:r['metrics']['mae']) if good else None;row=dict(id=name,scores=scores,selected=selected);save(dest/'result.json',row);joblib.dump(dict(scaler=sc,estimator=est),dest/'model.joblib');np.savez_compressed(dest/'support.npz',train=dt,validation=dv);results.append(row);print(name,selected,flush=True)
    save(folder/'comparison.json',dict(baseline=base,results=results))


if __name__=='__main__':main()
