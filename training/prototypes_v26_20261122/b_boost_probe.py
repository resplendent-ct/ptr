"""Compact source-only symmetric and regularized boosted regression."""
from health_prototypes import *
from catboost import CatBoostRegressor
from xgboost import XGBRegressor


def main():
    folder=OUT/'B-boost';folder.mkdir(exist_ok=True);m=app.backend('B').load(parent('B'));tr,_,_=dataset('B','train',m);va,_,_=dataset('B','validation',m);x=m.normalized(tr['x']);xv=m.normalized(va['x']);pv=m.predict(va['x']);base=score('B',va['y'],pv);old=app.policy.regression_ranges(pv,va['y']);results=[]
    configs=[dict(family=f,target=t,depth=d,loss=l) for f in ['cat','xgb'] for t in ['raw','sqrt'] for d in [4,6] for l in ['RMSE','MAE']]
    save(folder/'protocol.json',dict(configs=configs,baseline=base,fit='Only source rows. Fixed800 trees; development only screens mixture. No validation fitting or stopping.',guards='Both pooled errors improve; both short-life errors within3%.'))
    for cfg in configs:
        name='-'.join(str(v) for v in cfg.values());dest=folder/name;dest.mkdir(exist_ok=True)
        if (dest/'result.json').exists():results.append(read(dest/'result.json'));continue
        y=np.sqrt(tr['y']) if cfg['target']=='sqrt' else tr['y']
        if cfg['family']=='cat':est=CatBoostRegressor(iterations=800,depth=cfg['depth'],learning_rate=.035,l2_leaf_reg=30,loss_function=cfg['loss'],thread_count=1,random_seed=42,allow_writing_files=False,verbose=False)
        else:est=XGBRegressor(n_estimators=800,max_depth=cfg['depth'],learning_rate=.035,min_child_weight=20,reg_lambda=30,subsample=.8,colsample_bytree=.8,n_jobs=1,random_state=42,tree_method='hist',objective='reg:squarederror' if cfg['loss']=='RMSE' else 'reg:absoluteerror')
        est.fit(x,y);q=est.predict(xv);direct=np.maximum(q,0)**2 if cfg['target']=='sqrt' else q;scores=[]
        for cap in [60.,240.,0.]:
            delta=direct-pv;delta=cap*np.tanh(delta/cap) if cap else delta
            for strength in [.25,.5,1.]:
                p=np.maximum(0.,pv+strength*delta);s=score('B',va['y'],p);r=app.policy.regression_ranges(p,va['y']);passed=app.improves('B',s,base) and r[0]['mae']<=old[0]['mae']*1.03 and r[0]['rmse']<=old[0]['rmse']*1.03;scores.append(dict(cap=cap,strength=strength,metrics=s,passed=passed))
        good=[r for r in scores if r['passed']];selected=min(good,key=lambda r:r['metrics']['mae']) if good else None;row=dict(id=name,scores=scores,selected=selected);save(dest/'result.json',row);joblib.dump(est,dest/'model.joblib');np.savez_compressed(dest/'predictions.npz',direct=direct,parent=pv);results.append(row);print(name,selected,flush=True)
    save(folder/'comparison.json',dict(baseline=base,results=results))


if __name__=='__main__':main()
