"""Source-only nonlinear target regression with device balancing."""
from health_prototypes import *
from sklearn.ensemble import HistGradientBoostingRegressor,ExtraTreesRegressor


def main():
    folder=OUT/'B-targets';folder.mkdir(exist_ok=True);cp=parent('B');m=app.backend('B').load(cp);tr,_,_=dataset('B','train',m);va,_,_=dataset('B','validation',m);pt=m.predict(tr['x']);pv=m.predict(va['x']);base=score('B',va['y'],pv);old_ranges=app.policy.regression_ranges(pv,va['y']);_,inv,counts=np.unique(tr['groups'],return_inverse=True,return_counts=True)
    configs=[dict(transform=t,power=p,loss=loss) for t in ['log','sqrt','identity'] for p in [0.,.5,1.] for loss in ['squared_error','absolute_error']]
    save(folder/'protocol.json',dict(configs=configs,baseline=base,fit='Training inputs/labels only; sample weights use explicit source device membership. Inference uses no IDs.',guard='Pooled MAE and RMSE improve; short-life MAE/RMSE within3%.'))
    results=[];x=m.normalized(tr['x']);xv=m.normalized(va['x'])
    for cfg in configs:
        name='-'.join(str(v) for v in cfg.values());dest=folder/name;dest.mkdir(exist_ok=True)
        if (dest/'result.json').exists():results.append(read(dest/'result.json'));continue
        y=np.log1p(tr['y']) if cfg['transform']=='log' else np.sqrt(tr['y']) if cfg['transform']=='sqrt' else tr['y'];w=counts[inv].astype(float)**(-cfg['power']);w/=w.mean()
        est=HistGradientBoostingRegressor(loss=cfg['loss'],max_iter=450,learning_rate=.04,max_leaf_nodes=15,min_samples_leaf=30,l2_regularization=10.,early_stopping=False,random_state=42).fit(x,y,sample_weight=w);raw=est.predict(xv);direct=np.expm1(np.clip(raw,-10,12)) if cfg['transform']=='log' else np.maximum(raw,0)**2 if cfg['transform']=='sqrt' else raw;scores=[]
        for strength in [.1,.25,.5,.75,1.]:
            for cap in [60.,240.,0.]:
                delta=direct-pv;delta=cap*np.tanh(delta/cap) if cap else delta;p=np.maximum(0.,pv+strength*delta);s=score('B',va['y'],p);ranges=app.policy.regression_ranges(p,va['y']);passed=app.improves('B',s,base) and ranges[0]['mae']<=old_ranges[0]['mae']*1.03 and ranges[0]['rmse']<=old_ranges[0]['rmse']*1.03;scores.append(dict(strength=strength,cap=cap,metrics=s,passed=passed))
        eligible=[r for r in scores if r['passed']];selected=min(eligible,key=lambda r:r['metrics']['mae']) if eligible else None;joblib.dump(est,dest/'model.joblib');np.savez_compressed(dest/'predictions.npz',direct=direct,parent=pv);r=dict(config=cfg,scores=scores,selected=selected);save(dest/'result.json',r);results.append(r);print(name,selected,flush=True)
    save(folder/'comparison.json',dict(baseline=base,results=results))

if __name__=='__main__':main()
