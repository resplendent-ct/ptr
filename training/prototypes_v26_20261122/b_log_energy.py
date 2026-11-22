"""True logarithmic band energy calibration on source life ranges."""
from b_longlife_probe import *


def main():
    folder=OUT/'B-log-energy';folder.mkdir(exist_ok=True);m=app.backend('B').load(parent('B'));tr,_,_=dataset('B','train',m);va,_,_=dataset('B','validation',m);pv=m.predict(va['x']);base=score('B',va['y'],pv);old=app.policy.regression_ranges(pv,va['y']);kernel=np.load(OUT/'B-kernel/all-10.0-1.0/predictions.npz')['heads'][:,0];results=[]
    configs=[dict(view=v,cutoff=c,degree=d) for v in ['energy','energy-frequency','energy-pattern'] for c in [0.,240.,500.] for d in [1,2]]
    save(folder/'protocol.json',dict(configs=configs,fit='Log absolute energy with source-only standardization, polynomial expansion and ridge fit. No validation coefficient fitting.',baseline=base))
    for cfg in configs:
        name='-'.join(str(v) for v in cfg.values());dest=folder/name;dest.mkdir(exist_ok=True);ix=[2,19] if cfg['view']=='energy' else [2,19,4,21,14,31] if cfg['view']=='energy-frequency' else [0,1,2,17,18,19];mask=tr['y']>=cfg['cutoff'];x=np.log(np.maximum(abs(tr['x'][:,ix]),1e-12));xv=np.log(np.maximum(abs(va['x'][:,ix]),1e-12));sc=StandardScaler().fit(x[mask]);poly=PolynomialFeatures(degree=cfg['degree'],include_bias=False);x=poly.fit_transform(sc.transform(x));xv=poly.transform(sc.transform(xv));est=Ridge(alpha=10.).fit(x[mask],tr['y'][mask]);direct=est.predict(xv);scores=[]
        for negative_floor in [0.,240.,500.]:
            for positive_floor in [240.,500.,750.]:
                delta=direct-pv;gate=np.clip((pv-np.where(delta<0,negative_floor,positive_floor))/240.,0,1)
                for cap in [120.,240.,0.]:
                    shift=gate*(cap*np.tanh(delta/cap) if cap else delta)
                    for strength in [.25,.5,1.]:
                        for k in [0.,.5]:
                            p=np.maximum(0,pv+strength*shift+k*60*np.tanh((kernel-pv)/60));s=score('B',va['y'],p);r=app.policy.regression_ranges(p,va['y']);passed=app.improves('B',s,base) and r[0]['mae']<=old[0]['mae']*1.03 and r[0]['rmse']<=old[0]['rmse']*1.03;scores.append(dict(negative_floor=negative_floor,positive_floor=positive_floor,cap=cap,strength=strength,kernel_strength=k,metrics=s,passed=passed))
        good=[r for r in scores if r['passed']];selected=min(good,key=lambda r:r['metrics']['mae']) if good else None;row=dict(id=name,indices=ix,config=cfg,scores=scores,selected=selected);save(dest/'result.json',row);joblib.dump(dict(scaler=sc,polynomial=poly,estimator=est),dest/'model.joblib');np.savez_compressed(dest/'predictions.npz',direct=direct,parent=pv);results.append(row);print(name,selected,flush=True)
    save(folder/'comparison.json',dict(baseline=base,results=results))


if __name__=='__main__':main()
