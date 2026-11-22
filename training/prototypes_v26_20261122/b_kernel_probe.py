"""Source-only compact kernel regression on vibration views."""
from health_prototypes import *
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import euclidean_distances
from scipy.linalg import cho_factor,cho_solve


def view(m,x,kind):
    z=m.normalized(x)
    if kind=='all':return z
    if kind=='log':return np.sign(x)*np.log1p(abs(x))
    if kind=='ratios':return z[:,68:]
    if kind=='horizontal':return z[:,34:51]
    if kind=='vertical':return z[:,51:68]
    raise ValueError(kind)


def main():
    folder=OUT/'B-kernel';folder.mkdir(exist_ok=True);m=app.backend('B').load(parent('B'));tr,_,_=dataset('B','train',m);va,_,_=dataset('B','validation',m);pv=m.predict(va['x']);base=score('B',va['y'],pv);old=app.policy.regression_ranges(pv,va['y']);results=[]
    save(folder/'protocol.json',dict(fit='512 source-feature k-means centers. Regularized kernel coefficients fit source labels only. No groups or identities at fit or predict.',views=['all','log','ratios','horizontal','vertical'],bandwidths=[.1,1.,10.],ridge=[.01,1.,100.],target=['raw','sqrt'],baseline=base))
    for kind in ['all','log','ratios','horizontal','vertical']:
        scaler=StandardScaler().fit(view(m,tr['x'],kind));x=np.clip(scaler.transform(view(m,tr['x'],kind)),-10,10);xv=np.clip(scaler.transform(view(m,va['x'],kind)),-10,10);km=MiniBatchKMeans(n_clusters=512,random_state=42,n_init=3,batch_size=2048,max_iter=100).fit(x);centers=km.cluster_centers_;d=euclidean_distances(x,centers,squared=True);dv=euclidean_distances(xv,centers,squared=True);dc=euclidean_distances(centers,centers,squared=True);scale=np.median(dc[dc>0]);targets=np.stack([tr['y'],np.sqrt(tr['y'])],1);ym=targets.mean(0);ys=targets.std(0);targets=(targets-ym)/ys
        for band in [.1,1.,10.]:
            phi=np.exp(-d/(scale*band));phiv=np.exp(-dv/(scale*band));kc=np.exp(-dc/(scale*band));gram=phi.T@phi;right=phi.T@targets
            for alpha in [.01,1.,100.]:
                name=f'{kind}-{band}-{alpha}';dest=folder/name;dest.mkdir(exist_ok=True)
                if (dest/'result.json').exists():results.append(read(dest/'result.json'));continue
                coef=cho_solve(cho_factor(gram+alpha*kc+np.eye(512)*1e-7),right);heads=phiv@coef*ys+ym;heads[:,1]=np.maximum(heads[:,1],0)**2;scores=[]
                for index,target in enumerate(['raw','sqrt']):
                    direct=heads[:,index]
                    for cap in [60.,240.,0.]:
                        delta=direct-pv;delta=cap*np.tanh(delta/cap) if cap else delta
                        for strength in [.1,.25,.5,1.]:
                            p=np.maximum(0.,pv+strength*delta);s=score('B',va['y'],p);r=app.policy.regression_ranges(p,va['y']);passed=app.improves('B',s,base) and r[0]['mae']<=old[0]['mae']*1.03 and r[0]['rmse']<=old[0]['rmse']*1.03;scores.append(dict(target=target,cap=cap,strength=strength,metrics=s,passed=passed))
                good=[r for r in scores if r['passed']];selected=min(good,key=lambda r:r['metrics']['mae']) if good else None;row=dict(id=name,scores=scores,selected=selected);save(dest/'result.json',row);np.savez_compressed(dest/'model.npz',mean=scaler.mean_,scale=scaler.scale_,centers=centers,coef=coef,ym=ym,ys=ys,kernel_scale=scale*band);np.savez_compressed(dest/'predictions.npz',heads=heads,parent=pv);results.append(row);print(name,selected,flush=True)
    save(folder/'comparison.json',dict(baseline=base,results=results))


if __name__=='__main__':main()
