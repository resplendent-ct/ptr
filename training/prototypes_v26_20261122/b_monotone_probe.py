"""Source-only monotone high-frequency degradation regression."""
from health_prototypes import *
from sklearn.ensemble import HistGradientBoostingRegressor


def main():
    folder=OUT/'B-monotone';folder.mkdir(exist_ok=True);m=app.backend('B').load(parent('B'));tr,_,_=dataset('B','train',m);va,_,_=dataset('B','validation',m);pv=m.predict(va['x']);base=score('B',va['y'],pv);old=app.policy.regression_ranges(pv,va['y']);results=[]
    configs=[dict(view=k,loss=l,leaves=n) for k in ['all','selected','physical'] for l in ['squared_error','absolute_error','q.6','q.75'] for n in [7,31]]
    save(folder/'protocol.json',dict(configs=configs,fit='Source rows only; high-frequency energy has negative lifetime sign in 8/9 source bearings. Monotone signs are fixed from this source diagnostic. Device IDs do not enter the model.',baseline=base))
    for cfg in configs:
        name='-'.join(str(v) for v in cfg.values());dest=folder/name;dest.mkdir(exist_ok=True)
        if (dest/'result.json').exists():results.append(read(dest/'result.json'));continue
        idx=list(range(34)) if cfg['view']=='all' else [2,19,4,21,14,31,15,32,6,23] if cfg['view']=='selected' else [2,19,8,25,11,28,4,21,14,31]
        x=np.sign(tr['x'][:,idx])*np.log1p(abs(tr['x'][:,idx]));xv=np.sign(va['x'][:,idx])*np.log1p(abs(va['x'][:,idx]));monotone=[-1 if j in ([2,19,8,25,11,28] if cfg['view']=='physical' else [2,19]) else 0 for j in idx];loss=cfg['loss'];q=float(loss[1:]) if loss.startswith('q') else None
        est=HistGradientBoostingRegressor(loss='quantile' if q else loss,quantile=q,max_iter=500,max_leaf_nodes=cfg['leaves'],learning_rate=.035,min_samples_leaf=30,l2_regularization=20.,monotonic_cst=monotone,early_stopping=False,random_state=42).fit(x,tr['y']);direct=est.predict(xv);scores=[]
        for cap in [60.,240.,0.]:
            delta=direct-pv;delta=cap*np.tanh(delta/cap) if cap else delta
            for strength in [.25,.5,1.]:
                p=np.maximum(0.,pv+strength*delta);s=score('B',va['y'],p);r=app.policy.regression_ranges(p,va['y']);passed=app.improves('B',s,base) and r[0]['mae']<=old[0]['mae']*1.03 and r[0]['rmse']<=old[0]['rmse']*1.03;scores.append(dict(cap=cap,strength=strength,metrics=s,passed=passed))
        good=[r for r in scores if r['passed']];selected=min(good,key=lambda r:r['metrics']['mae']) if good else None;row=dict(id=name,indices=idx,monotone=monotone,scores=scores,selected=selected);save(dest/'result.json',row);joblib.dump(est,dest/'model.joblib');np.savez_compressed(dest/'predictions.npz',direct=direct,parent=pv);results.append(row);print(name,selected,flush=True)
    save(folder/'comparison.json',dict(baseline=base,results=results))


if __name__=='__main__':main()
