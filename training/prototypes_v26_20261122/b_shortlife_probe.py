"""Source classifier activates a low-RUL expert using current inputs only."""
from health_prototypes import *
from sklearn.ensemble import HistGradientBoostingClassifier,HistGradientBoostingRegressor


def main():
    folder=OUT/'B-shortlife';folder.mkdir(exist_ok=True);m=app.backend('B').load(parent('B'));tr,_,_=dataset('B','train',m);va,_,_=dataset('B','validation',m);pv=m.predict(va['x']);old=app.policy.regression_ranges(pv,va['y']);kernel=np.load(OUT/'B-kernel/all-10.0-1.0/predictions.npz')['heads'][:,0];long=np.load(OUT/'B-longlife/energy-240.0-ridge/predictions.npz')['direct'];delta=long-pv;gate=np.clip((pv-np.where(delta<0,0.,750.))/240.,0,1);basepred=np.maximum(0,pv+.5*gate*delta+.5*60*np.tanh((kernel-pv)/60));base=score('B',va['y'],basepred);results=[]
    configs=[dict(cutoff=c,view=v,leaves=n) for c in [120.,240.,500.] for v in ['all','true_log'] for n in [7,15]]
    save(folder/'protocol.json',dict(configs=configs,baseline=base,fit='Binary source lifetime-stage classifier with balanced classes; source low-RUL regressor. Query activation uses predicted stage only, no query labels or metadata.',guard='Improves both errors from spectral+kernel screen; parent short-life guard retained.'))
    for cfg in configs:
        name='-'.join(str(v) for v in cfg.values());dest=folder/name;dest.mkdir(exist_ok=True)
        if (dest/'result.json').exists():results.append(read(dest/'result.json'));continue
        x=m.normalized(tr['x']) if cfg['view']=='all' else np.sign(tr['x'])*np.log(np.maximum(abs(tr['x']),1e-12));xv=m.normalized(va['x']) if cfg['view']=='all' else np.sign(va['x'])*np.log(np.maximum(abs(va['x']),1e-12));short=tr['y']<=cfg['cutoff'];cl=HistGradientBoostingClassifier(max_iter=200,max_leaf_nodes=cfg['leaves'],learning_rate=.04,min_samples_leaf=30,l2_regularization=10.,early_stopping=False,random_state=42,class_weight='balanced').fit(x,short);reg=HistGradientBoostingRegressor(loss='absolute_error',max_iter=250,max_leaf_nodes=cfg['leaves'],learning_rate=.04,min_samples_leaf=20,l2_regularization=10.,early_stopping=False,random_state=42).fit(x[short],tr['y'][short]);q=cl.predict_proba(xv)[:,1];direct=reg.predict(xv);scores=[]
        for threshold in [.5,.7,.9,.97,.99]:
            for width in [.05,.2]:
                gate=np.clip((q-threshold)/width,0,1)
                for strength in [.25,.5,1.]:
                    p=np.maximum(0.,basepred+strength*gate*np.minimum(0,direct-basepred));s=score('B',va['y'],p);r=app.policy.regression_ranges(p,va['y']);passed=app.improves('B',s,base) and r[0]['mae']<=old[0]['mae']*1.03 and r[0]['rmse']<=old[0]['rmse']*1.03;scores.append(dict(threshold=threshold,width=width,strength=strength,metrics=s,passed=passed))
        good=[r for r in scores if r['passed']];selected=min(good,key=lambda r:r['metrics']['mae']) if good else None;row=dict(id=name,config=cfg,scores=scores,selected=selected);save(dest/'result.json',row);joblib.dump(dict(classifier=cl,regressor=reg),dest/'models.joblib');np.savez_compressed(dest/'predictions.npz',direct=direct,probability=q,parent=pv,baseline=basepred);results.append(row);print(name,selected,flush=True)
    save(folder/'comparison.json',dict(baseline=base,results=results))


if __name__=='__main__':main()
