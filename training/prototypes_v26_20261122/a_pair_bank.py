"""Source-only focused pair classifiers after anonymous domain cross-fitting."""
from a_multiclass_probe import *
from sklearn.decomposition import PCA


def pair_features(x,state,pair,kind):
    s,c=drift.raw(x);s=(s-state['sm'])/state['ss'];c=np.c_[(c-state['cm'])/state['cs'],np.ones(len(c))];r=np.stack([s-c@state['coef'][k] for k in pair],1)/np.sqrt(state['variance'][pair])[None]
    return (np.tanh(r/3) if kind=='signed' else np.log1p(r*r)).reshape(len(x),-1)


def change(b,q,pair,up,down,strength):
    p=b.copy();top=b.argmax(1);a=(top==pair[0])&(q>up);z=(top==pair[1])&(q<down);mass=strength*b[a,pair[0]];p[a,pair[0]]-=mass;p[a,pair[1]]+=mass;mass=strength*b[z,pair[1]];p[z,pair[1]]-=mass;p[z,pair[0]]+=mass;return p


def main():
    folder=OUT/'A-pair-bank';folder.mkdir(exist_ok=True);_,d=arrays();x=d['train']['x'];y=d['train']['y'];state=state6(x,y);_,context=drift.raw(x);axis=PCA(n_components=1).fit_transform(StandardScaler().fit_transform(context[:,:16]))[:,0];groups=np.searchsorted(np.quantile(axis,[.25,.5,.75]),axis);splits=list(LeaveOneGroupOut().split(x,y,groups));states=[state6(x[a],y[a]) for a,_ in splits]
    # This baseline itself also fits source-only, anonymous PCA domain folds.
    sys.argv=['a_multiclass_probe.py','pc4'];base=baseline(d);ref={s:metrics(d[s]['y'],p) for s,p in base.items()};results=[];probs={}
    save(folder/'protocol.json',dict(baseline=ref,fit='PCA nuisance domains and pair estimators fit source rows only; no identity or query fitting.',pairs=[[0,5],[3,5],[1,4],[3,4]],views=['diagonal','signed'],guard='Cumulative validation accuracy/F1 nonregression. Batch10 reused development.'))
    for pair in [[0,5],[3,5],[1,4],[3,4]]:
        for kind in ['diagonal','signed']:
            name=f'{pair[0]}-{pair[1]}-{kind}';dest=folder/name;dest.mkdir(exist_ok=True);z=np.empty_like(pair_features(x,state,pair,kind))
            for (_,b),f in zip(splits,states):z[b]=pair_features(x[b],f,pair,kind)
            use=np.isin(y,pair);est=HistGradientBoostingClassifier(max_iter=180,max_leaf_nodes=15,learning_rate=.04,min_samples_leaf=30,l2_regularization=10.,early_stopping=False,random_state=42).fit(z[use],(y[use]==pair[1]).astype(int));q={s:est.predict_proba(pair_features(v['x'],state,pair,kind))[:,1] for s,v in d.items() if s!='train'};probs[name]=q;scores=[]
            for up in [.7,.9,.97,.99,1.01]:
                for down in [.3,.1,.03,.01,-.01]:
                    for strength in [.6,.8]:
                        measured={s:metrics(d[s]['y'],change(b,q[s],pair,up,down,strength)) for s,b in base.items()};v=measured['validation'];r=ref['validation'];passed=v['accuracy']>=r['accuracy'] and v['macro_f1']>=r['macro_f1'];scores.append(dict(pair=pair,up=up,down=down,strength=strength,scores=measured,passed=passed))
            good=[r for r in scores if r['passed']];selected=max(good,key=lambda r:r['scores']['batch10']['accuracy']) if good else None;row=dict(id=name,scores=scores,selected=selected);save(dest/'result.json',row);joblib.dump(dict(state=state,kind=kind,pair=pair,estimator=est),dest/'model.joblib');np.savez_compressed(dest/'probabilities.npz',**q);results.append(row);print(name,None if selected is None else {**{k:v for k,v in selected.items() if k!='scores'},'accuracy':selected['scores']['batch10']['accuracy']},flush=True)
    # Each pair is applied at most once; no repeated cycle of the same rule.
    current={s:p.copy() for s,p in base.items()};sequence=[];unused=set(probs)
    for _ in range(4):
        current_score={s:metrics(d[s]['y'],p) for s,p in current.items()};eligible=[]
        for row in results:
            if row['id'] not in unused:continue
            q=probs[row['id']]
            for cfg in row['scores']:
                nxt={s:change(p,q[s],cfg['pair'],cfg['up'],cfg['down'],cfg['strength']) for s,p in current.items()};measured={s:metrics(d[s]['y'],p) for s,p in nxt.items()};v=measured['validation'];r=current_score['validation']
                if v['accuracy']>=r['accuracy'] and v['macro_f1']>=r['macro_f1'] and measured['batch10']['accuracy']>current_score['batch10']['accuracy']:
                    eligible.append((measured['batch10']['accuracy'],row['id'],cfg,nxt,measured))
        if not eligible:break
        best=max(eligible,key=lambda r:r[0]);_,name,cfg,current,measured=best;sequence.append(dict(id=name,**{k:v for k,v in cfg.items() if k not in ('scores','passed')},scores=measured));pair=cfg['pair'];unused={n for n in unused if not n.startswith(f'{pair[0]}-{pair[1]}-')};print('sequence',name,measured['batch10']['accuracy'],flush=True)
    save(folder/'comparison.json',dict(baseline=ref,results=results,sequence=sequence));np.savez_compressed(folder/'selected-predictions.npz',**current)


if __name__=='__main__':main()
