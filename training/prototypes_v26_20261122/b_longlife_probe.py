"""Source long-life regressions with prediction-based activation."""
from health_prototypes import *
from sklearn.linear_model import Ridge,HuberRegressor
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.ensemble import HistGradientBoostingRegressor


def main():
    folder=OUT/'B-longlife';folder.mkdir(exist_ok=True);m=app.backend('B').load(parent('B'));tr,_,_=dataset('B','train',m);va,_,_=dataset('B','validation',m);pv=m.predict(va['x']);base=score('B',va['y'],pv);old=app.policy.regression_ranges(pv,va['y']);results=[]
    configs=[dict(view=v,cutoff=c,family=f) for v in ['energy','selected','all'] for c in [240.,500.,1000.] for f in ['ridge','huber','hist']]
    save(folder/'protocol.json',dict(configs=configs,fit='Expert fits only source observations with RUL above fixed cutoff. Query gate uses parent prediction, never actual query life or device.',baseline=base))
    for cfg in configs:
        name='-'.join(str(v) for v in cfg.values());dest=folder/name;dest.mkdir(exist_ok=True)
        if (dest/'result.json').exists():results.append(read(dest/'result.json'));continue
        ix=[2,19] if cfg['view']=='energy' else [2,19,8,25,11,28,14,31,15,32] if cfg['view']=='selected' else list(range(34));mask=tr['y']>=cfg['cutoff'];x=np.sign(tr['x'][:,ix])*np.log1p(abs(tr['x'][:,ix]));xv=np.sign(va['x'][:,ix])*np.log1p(abs(va['x'][:,ix]));sc=StandardScaler().fit(x[mask]);x=sc.transform(x);xv=sc.transform(xv)
        family=cfg['family'];est=Ridge(alpha=100.) if family=='ridge' else HuberRegressor(epsilon=1.35,alpha=1.,max_iter=1000) if family=='huber' else HistGradientBoostingRegressor(max_iter=350,learning_rate=.04,max_leaf_nodes=15,min_samples_leaf=30,l2_regularization=20.,early_stopping=False,random_state=42)
        est.fit(x[mask],tr['y'][mask]);direct=est.predict(xv);scores=[]
        for floor in [120.,240.,500.]:
            gate=np.clip((pv-floor)/240.,0,1)
            for cap in [60.,240.,0.]:
                delta=direct-pv;delta=cap*np.tanh(delta/cap) if cap else delta
                for strength in [.25,.5,1.]:
                    p=np.maximum(0.,pv+strength*gate*delta);s=score('B',va['y'],p);r=app.policy.regression_ranges(p,va['y']);passed=app.improves('B',s,base) and r[0]['mae']<=old[0]['mae']*1.03 and r[0]['rmse']<=old[0]['rmse']*1.03;scores.append(dict(floor=floor,cap=cap,strength=strength,metrics=s,passed=passed))
        good=[r for r in scores if r['passed']];selected=min(good,key=lambda r:r['metrics']['mae']) if good else None;row=dict(id=name,indices=ix,scores=scores,selected=selected);save(dest/'result.json',row);joblib.dump(dict(scaler=sc,estimator=est),dest/'model.joblib');np.savez_compressed(dest/'predictions.npz',direct=direct,parent=pv);results.append(row);print(name,selected,flush=True)
    save(folder/'comparison.json',dict(baseline=base,results=results))


if __name__=='__main__':main()
