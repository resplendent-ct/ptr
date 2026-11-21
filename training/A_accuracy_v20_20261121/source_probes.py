"""Source-only maximum-margin and intrinsic-feature probes. Not standalone submissions."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:os.environ[k]='1'
import sys,copy,time,math,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'training/A_generalization_v19_20261121'))
from experiment import app,gas_pair,FILES,data,score,sha,read,save
from sklearn.svm import SVC
from sklearn.multiclass import OneVsRestClassifier
OUT=ROOT/'output/A_accuracy_v20_20261121'
PARENT=ROOT/'output/A_generalization_v19_20261121/jobs/balanced-seed42/last.npz'
FAMILIES=['raw','log','normalized','shape','kinetics','split_kinetics','baseline_normalized','sensor_pattern','split_pattern','joint_invariant']

def transform(x,kind):
    z=np.log(np.maximum(abs(x),1e-6)).reshape(-1,16,8);shape=z[:,:,2:]-z[:,:,:1]
    dynamics=z[:,:,2:];split=dynamics.reshape(-1,16,2,3);split=split-split.mean(3,keepdims=True)
    if kind=='raw':return x
    if kind=='log':return z.reshape(-1,128)
    if kind=='normalized':return z[:,:,1]
    if kind=='shape':return shape.reshape(-1,96)
    if kind=='kinetics':return (dynamics-dynamics.mean(2,keepdims=True)).reshape(-1,96)
    if kind=='split_kinetics':return split.reshape(-1,96)
    if kind=='baseline_normalized':return np.concatenate([z[:,:,1:2],shape+z[:,:,1:2]],2).reshape(-1,112)
    if kind=='sensor_pattern':return (z-z.mean(1,keepdims=True)).reshape(-1,128)
    if kind=='split_pattern':return np.concatenate([split.reshape(-1,96),(z[:,:,1]-z[:,:,1].mean(1,keepdims=True))],1)
    if kind=='joint_invariant':return np.concatenate([shape.reshape(-1,96),split.reshape(-1,96),z[:,:,1]],1)
    raise ValueError(kind)

def run():
    dest=OUT/'margin-probes.json'
    if dest.exists():raise FileExistsError(dest)
    model=app.backend('A').load(PARENT);d={k:data(k,model) for k in ['source','old','new']};parent={k:model.predict(d[k]['x']) for k in ['old','new']}
    save(OUT/'margin-protocol.json',dict(parent_sha256=sha(PARENT),data_sha256={k:sha(v) for k,v in FILES.items()},families=FAMILIES,C=[1.,10.],gamma_multipliers=[.25,1.,4.],method='six one-versus-rest RBF SVM source-trained margins, temperature1 softmax',blend_weights=[.25,.5,.75],source_only_fit=True,target_labels_used_for_fit=False,target_statistics_used_for_fit=False,development_selection=True,source_rows=445,sealed_test_scored=False,standalone_is_diagnostic_only=True))
    rows=[];predictions={};start=time.monotonic()
    for kind in FAMILIES:
        raw=transform(d['source']['x'],kind);mean=raw.mean(0);scale=raw.std(0);scale[scale<1e-12]=1
        z={s:(transform(v['x'],kind)-mean)/scale for s,v in d.items()}
        for c in [1.,10.]:
            for g in [.25,1.,4.]:
                name=f'{kind}-C{c}-g{g}';clf=OneVsRestClassifier(SVC(C=c,gamma=g/raw.shape[1],class_weight='balanced',random_state=42)).fit(z['source'],d['source']['y'])
                probs={s:gas_pair.softmax(clf.decision_function(z[s])) for s in ['old','new']}
                metrics={s:score(d[s]['y'],p) for s,p in probs.items()};blends={str(w):{s:score(d[s]['y'],(1-w)*parent[s]+w*p) for s,p in probs.items()} for w in [.25,.5,.75]}
                rows.append(dict(id=name,kind=kind,C=c,gamma_multiplier=g,standalone=metrics,blends=blends));predictions.update({name+'__'+s:p for s,p in probs.items()})
                coef=np.zeros((len(raw),6));bias=np.zeros(6)
                for j,est in enumerate(clf.estimators_):coef[est.support_,j]=est.dual_coef_[0];bias[j]=est.intercept_[0]
                folder=OUT/'margin-models';folder.mkdir(exist_ok=True)
                np.savez_compressed(folder/(name+'.npz'),mean=mean,scale=scale,centers=z['source'],coef=coef,bias=bias,gamma=g/raw.shape[1])
        print('FINISHED',kind,'elapsed',round(time.monotonic()-start,1),flush=True)
    save(dest,dict(probes=rows));np.savez_compressed(OUT/'margin-predictions.npz',**predictions)
    flat=[]
    for r in rows:
        for mix,m in [('standalone',r['standalone'])]+list(r['blends'].items()):flat.append(dict(id=r['id'],mix=mix,scores={s:[v['macro_f1'],v['accuracy']] for s,v in m.items()}))
    print('TOP',json.dumps(sorted(flat,key=lambda r:-r['scores']['new'][1])[:12]),flush=True)
if __name__=='__main__':run()
