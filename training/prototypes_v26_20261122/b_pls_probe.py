"""Supervised source metric for compact smooth lifetime regression."""
from health_prototypes import *
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import euclidean_distances
from scipy.linalg import cho_factor,cho_solve


def main():
    folder=OUT/'B-pls';folder.mkdir(exist_ok=True);cp=ROOT/read(OUT/'B-spectral-continuation/comparison.json')['selected_checkpoint'];m=app.backend('B').load(cp);tr,_,_=dataset('B','train',m);va,_,_=dataset('B','validation',m);pv=m.predict(va['x']);base=score('B',va['y'],pv);old=app.policy.regression_ranges(pv,va['y']);results=[]
    configs=[dict(view=v,dimensions=d) for v in ['all','true_log'] for d in [2,4,8,16]]
    save(folder/'protocol.json',dict(configs=configs,fit='PLS directions,512 centers and kernel coefficients fit source x/y only. No source membership or target projection.',baseline=base,parent_sha256=sha(cp)))
    for cfg in configs:
        x=m.normalized(tr['x']) if cfg['view']=='all' else np.sign(tr['x'])*np.log(np.maximum(abs(tr['x']),1e-12));xv=m.normalized(va['x']) if cfg['view']=='all' else np.sign(va['x'])*np.log(np.maximum(abs(va['x']),1e-12));sc=StandardScaler().fit(x);z=np.clip(sc.transform(x),-10,10);zv=np.clip(sc.transform(xv),-10,10);pls=PLSRegression(n_components=cfg['dimensions'],scale=False,max_iter=1000).fit(z,tr['y']);z=pls.transform(z);zv=pls.transform(zv);km=MiniBatchKMeans(n_clusters=512,random_state=42,n_init=3,batch_size=2048,max_iter=100).fit(z);centers=km.cluster_centers_;ds=euclidean_distances(z,centers,squared=True);dv=euclidean_distances(zv,centers,squared=True);dc=euclidean_distances(centers,centers,squared=True);scale=np.median(dc[dc>0]);ym=tr['y'].mean();ys=tr['y'].std();target=(tr['y']-ym)/ys
        for band in [.1,1.,10.]:
            phi=np.exp(-ds/(scale*band));phiv=np.exp(-dv/(scale*band));kc=np.exp(-dc/(scale*band));gram=phi.T@phi;right=phi.T@target
            for alpha in [1.,100.]:
                name=f"{cfg['view']}-{cfg['dimensions']}-{band}-{alpha}";dest=folder/name;dest.mkdir(exist_ok=True)
                if (dest/'result.json').exists():results.append(read(dest/'result.json'));continue
                coef=cho_solve(cho_factor(gram+alpha*kc+np.eye(512)*1e-7),right);direct=phiv@coef*ys+ym;scores=[]
                for cap in [30.,120.,0.]:
                    delta=direct-pv;delta=cap*np.tanh(delta/cap) if cap else delta
                    for strength in [.1,.25,.5,1.]:
                        p=np.maximum(0.,pv+strength*delta);s=score('B',va['y'],p);r=app.policy.regression_ranges(p,va['y']);passed=app.improves('B',s,base) and r[0]['mae']<=old[0]['mae']*1.03 and r[0]['rmse']<=old[0]['rmse']*1.03;scores.append(dict(cap=cap,strength=strength,metrics=s,passed=passed))
                good=[r for r in scores if r['passed']];selected=min(good,key=lambda r:r['metrics']['mae']) if good else None;row=dict(id=name,scores=scores,selected=selected);save(dest/'result.json',row);joblib.dump(dict(scaler=sc,pls=pls,centers=centers,coef=coef,ym=ym,ys=ys,kernel_scale=scale*band),dest/'model.joblib');np.savez_compressed(dest/'predictions.npz',direct=direct,parent=pv);results.append(row);print(name,selected,flush=True)
    save(folder/'comparison.json',dict(baseline=base,results=results))


if __name__=='__main__':main()
