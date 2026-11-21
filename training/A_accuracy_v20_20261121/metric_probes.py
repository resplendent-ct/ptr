"""Supervised source within-class covariance metric and intrinsic feature kernels."""
from source_probes import *
from scipy.linalg import eigh
KINDS=['normalized','shape','split_kinetics','baseline_normalized']
def run():
    dest=OUT/'metric-probes.json'
    if dest.exists():raise FileExistsError(dest)
    m=app.backend('A').load(PARENT);d={s:data(s,m) for s in ['source','old','new']};parent={s:m.predict(d[s]['x']) for s in ['old','new']}
    save(OUT/'metric-protocol.json',dict(families=KINDS,within_class_covariance_shrinkage=[.1,.5],C=[1.,10.],gamma_multipliers=[1.],blend_weights=[.25,.5],source_only_fit=True,source_only_supervised_metric=True,development_selection=True,sealed_test_scored=False))
    rows=[];predictions={};y=d['source']['y'];start=time.monotonic()
    for kind in KINDS:
        raw=transform(d['source']['x'],kind);mean=raw.mean(0);scale=raw.std(0);scale[scale<1e-12]=1
        z={s:(transform(v['x'],kind)-mean)/scale for s,v in d.items()};res=z['source'].copy()
        for c in range(6):res[y==c]-=z['source'][y==c].mean(0)
        cov=res.T@res/len(res)
        for shrink in [.1,.5]:
            covreg=(1-shrink)*cov+shrink*np.eye(len(cov))*np.trace(cov)/len(cov);eig,U=eigh(covreg);metric=U@np.diag(1/np.sqrt(np.maximum(eig,1e-8)))@U.T
            v={s:a@metric for s,a in z.items()};gamma=1/np.mean(np.sum(v['source']**2,axis=1))
            for c in [1.,10.]:
                name=f'{kind}-shrink{shrink}-C{c}';clf=OneVsRestClassifier(SVC(C=c,gamma=gamma,class_weight='balanced',random_state=42)).fit(v['source'],y);probs={s:gas_pair.softmax(clf.decision_function(v[s])) for s in ['old','new']}
                rows.append(dict(id=name,kind=kind,shrinkage=shrink,C=c,standalone={s:score(d[s]['y'],p) for s,p in probs.items()},blends={str(w):{s:score(d[s]['y'],(1-w)*parent[s]+w*p) for s,p in probs.items()} for w in [.25,.5]}));predictions.update({name+'__'+s:p for s,p in probs.items()})
        print('FINISHED',kind,round(time.monotonic()-start,1),flush=True)
    save(dest,dict(probes=rows));np.savez_compressed(OUT/'metric-predictions.npz',**predictions)
    flat=[]
    for row in rows:
        for mix,metrics in [('standalone',row['standalone'])]+list(row['blends'].items()):flat.append(dict(id=row['id'],mix=mix,scores={s:[v['macro_f1'],v['accuracy']] for s,v in metrics.items()}))
    print('TOP',json.dumps(sorted(flat,key=lambda r:-r['scores']['new'][1])[:8]),flush=True)
if __name__=='__main__':run()
