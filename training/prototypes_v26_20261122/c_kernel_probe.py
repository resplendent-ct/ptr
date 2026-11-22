"""Condition-specific compact kernel regression using only source rows."""
from health_prototypes import *
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import euclidean_distances
from scipy.linalg import cho_factor,cho_solve


def main():
    folder=OUT/'C-kernel';folder.mkdir(exist_ok=True);m=app.backend('C').load(parent('C'));tr,_,_=dataset('C','train',m);va,_,_=dataset('C','validation',m);lt,xt=features('C',m,tr['x']);lv,xv=features('C',m,va['x']);pt=m.predict(tr['x']);pv=m.predict(va['x']);base=score('C',va['y'],pv);results=[]
    save(folder/'protocol.json',dict(fit='Condition categories from current settings. Within each condition, source-only PCA,320 centers and ridge kernel coefficients. No metadata.',baseline=base,dimensions=[8,14],bandwidths=[.1,1.,10.],ridge=[.1,10.,1000.]))
    for dims in [8,14]:
        cached=[]
        for group in range(6):
            mask=lt==group;valid=lv==group;sc=StandardScaler().fit(xt[mask]);pca=PCA(n_components=dims,svd_solver='full').fit(sc.transform(xt[mask]));z=pca.transform(sc.transform(xt[mask]));zv=pca.transform(sc.transform(xv[valid]));km=MiniBatchKMeans(n_clusters=320,random_state=42,n_init=3,batch_size=2048,max_iter=100).fit(z);centers=km.cluster_centers_;ds=euclidean_distances(z,centers,squared=True);dv=euclidean_distances(zv,centers,squared=True);dc=euclidean_distances(centers,centers,squared=True);scale=np.median(dc[dc>0]);targets=np.stack([tr['y'][mask],tr['y'][mask]-pt[mask]],1);ym=targets.mean(0);ys=targets.std(0);t=(targets-ym)/ys;cached.append(dict(group=group,scaler=sc,pca=pca,centers=centers,ds=ds,dv=dv,dc=dc,scale=scale,t=t,ym=ym,ys=ys))
        for band in [.1,1.,10.]:
            matrices=[]
            for r in cached:
                phi=np.exp(-r['ds']/(r['scale']*band));matrices.append((phi.T@phi,phi.T@r['t'],np.exp(-r['dv']/(r['scale']*band)),np.exp(-r['dc']/(r['scale']*band))))
            for alpha in [.1,10.,1000.]:
                name=f'{dims}-{band}-{alpha}';dest=folder/name;dest.mkdir(exist_ok=True)
                if (dest/'result.json').exists():results.append(read(dest/'result.json'));continue
                predictions=np.zeros((len(pv),2));fitted=[]
                for r,(gram,right,phiv,kc) in zip(cached,matrices):
                    coef=cho_solve(cho_factor(gram+alpha*kc+np.eye(320)*1e-7),right);predictions[lv==r['group']]=phiv@coef*r['ys']+r['ym'];fitted.append({**{k:r[k] for k in ['group','scaler','pca','centers','ym','ys']},'coef':coef,'kernel_scale':r['scale']*band})
                scores=[]
                for index,mode in enumerate(['direct','residual']):
                    delta=predictions[:,index]-pv if index==0 else predictions[:,index]
                    for positive in [.25,.5,1.]:
                        for cap in [10.,30.]:
                            shift=cap*np.tanh(delta/cap);shift=np.where(shift>0,positive*shift,shift)
                            for strength in [.1,.25,.5,1.]:
                                p=np.maximum(0.,pv+strength*shift);s=score('C',va['y'],p);scores.append(dict(mode=mode,positive=positive,cap=cap,strength=strength,metrics=s,passed=app.improves('C',s,base)))
                good=[r for r in scores if r['passed']];selected=min(good,key=lambda r:r['metrics']['rmse']) if good else None;row=dict(id=name,scores=scores,selected=selected);save(dest/'result.json',row);joblib.dump(fitted,dest/'models.joblib');np.savez_compressed(dest/'predictions.npz',heads=predictions,parent=pv);results.append(row);print(name,selected,flush=True)
    save(folder/'comparison.json',dict(baseline=base,results=results))


if __name__=='__main__':main()
