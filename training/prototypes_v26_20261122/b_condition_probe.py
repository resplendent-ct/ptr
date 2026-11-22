"""Source condition experts; current numerical features select the expert."""
from health_prototypes import *
from sklearn.ensemble import HistGradientBoostingClassifier,HistGradientBoostingRegressor,ExtraTreesClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis,QuadraticDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler


def main():
    folder=OUT/'B-conditions';folder.mkdir(exist_ok=True);m=app.backend('B').load(parent('B'));tr,_,_=dataset('B','train',m);va,_,_=dataset('B','validation',m);x=m.normalized(tr['x']);xv=m.normalized(va['x']);c=np.array([int(g[7])-1 for g in tr['groups']]);pv=m.predict(va['x']);base=score('B',va['y'],pv);old=app.policy.regression_ranges(pv,va['y']);results=[]
    save(folder/'protocol.json',dict(fit='Source device membership supplies operating-condition labels for auxiliary classification only. Validation IDs never select experts; current numeric input only.',baseline=base,guards='MAE/RMSE improvement and short-life errors within3%.'))
    gates={}
    for family in ['hist','extra','lda']:
        if family=='hist':est=HistGradientBoostingClassifier(max_iter=150,max_leaf_nodes=7,l2_regularization=10.,early_stopping=False,random_state=42)
        elif family=='extra':est=ExtraTreesClassifier(n_estimators=100,min_samples_leaf=5,random_state=42,n_jobs=1)
        else:est=LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto')
        est.fit(x,c);gates[family]=est.predict_proba(xv);joblib.dump(est,folder/(family+'-gate.joblib'))
    for target in ['raw','sqrt','log']:
        for loss in ['squared_error','absolute_error']:
            for leaves in [7,15,31]:
                name=f'{target}-{loss}-{leaves}';dest=folder/name;dest.mkdir(exist_ok=True)
                if (dest/'result.json').exists():results.append(read(dest/'result.json'));continue
                y=tr['y'];t=np.sqrt(y) if target=='sqrt' else np.log1p(y) if target=='log' else y;models=[];heads=[]
                for k in range(3):
                    mask=c==k;est=HistGradientBoostingRegressor(loss=loss,max_iter=350,learning_rate=.04,max_leaf_nodes=leaves,min_samples_leaf=15,l2_regularization=10.,early_stopping=False,random_state=42).fit(x[mask],t[mask]);q=est.predict(xv);q=np.maximum(q,0)**2 if target=='sqrt' else np.expm1(np.clip(q,-10,12)) if target=='log' else q;models.append(est);heads.append(q)
                scores=[];pred=np.stack(heads,1)
                for gate,weights in gates.items():
                    for hard in [False,True]:
                        direct=pred[np.arange(len(pv)),weights.argmax(1)] if hard else (pred*weights).sum(1)
                        for cap in [60.,240.,0.]:
                            delta=direct-pv;delta=cap*np.tanh(delta/cap) if cap else delta
                            for strength in [.25,.5,1.]:
                                p=np.maximum(0.,pv+strength*delta);s=score('B',va['y'],p);r=app.policy.regression_ranges(p,va['y']);passed=app.improves('B',s,base) and r[0]['mae']<=old[0]['mae']*1.03 and r[0]['rmse']<=old[0]['rmse']*1.03;scores.append(dict(gate=gate,hard=hard,cap=cap,strength=strength,metrics=s,passed=passed))
                good=[r for r in scores if r['passed']];selected=min(good,key=lambda r:r['metrics']['mae']) if good else None;row=dict(id=name,scores=scores,selected=selected);save(dest/'result.json',row);joblib.dump(models,dest/'models.joblib');np.savez_compressed(dest/'predictions.npz',heads=pred,**gates);results.append(row);print(name,selected,flush=True)
    save(folder/'comparison.json',dict(baseline=base,results=results))


if __name__=='__main__':main()
