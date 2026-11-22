"""Cross-batch nuisance residual classifiers for six source gas classes."""
from a_crossfit_pair import *


def state6(x,y):
    s,c=drift.raw(x);sm=s.mean(0);ss=s.std(0);ss[ss<1e-10]=1.;cm=c.mean(0);cs=c.std(0);cs[cs<1e-10]=1.;s=(s-sm)/ss;c=np.c_[(c-cm)/cs,np.ones(len(c))];coefs=[];variances=[]
    for cls in range(6):
        q=c[y==cls];z=s[y==cls];reg=np.eye(q.shape[1]);reg[-1,-1]=0.;coef=np.linalg.solve(q.T@q+reg,q.T@z);r=z-q@coef;coefs.append(coef);variances.append(np.maximum(r.var(0),.01))
    return dict(sm=sm,ss=ss,cm=cm,cs=cs,coef=np.array(coefs),variance=np.array(variances))


def features6(x,state,kind):
    s,c=drift.raw(x);s=(s-state['sm'])/state['ss'];c=np.c_[(c-state['cm'])/state['cs'],np.ones(len(c))];r=np.stack([s-c@coef for coef in state['coef']],axis=1);squared=r*r/state['variance'][None]
    if kind=='sensor':squared=np.concatenate([squared[:,:,:96].reshape(-1,6,16,6).mean(3),squared[:,:,96:]],2)
    return (np.tanh(r/np.sqrt(state['variance'])[None]/3.) if kind=='signed' else np.log1p(squared)).reshape(len(x),-1)


def baseline(d):
    m=app.backend('A').load(ROOT/read(ROOT/'output/compensation_v25_20261122/A-joint-continuation/comparison.json')['selected_checkpoint']);base={s:m.predict(v['x']) for s,v in d.items() if s!='train'}
    cfg=read(OUT/('A-directions-domain' if len(sys.argv)>1 and sys.argv[1].startswith('pc') else 'A-directions-cluster' if len(sys.argv)>1 else 'A-directions')/'comparison.json')['ranked'][0];q=np.load(OUT/'A-crossfit-pair'/cfg['id']/'probabilities.npz')
    for split,b in base.items():
        top=b.argmax(1);a=(top==0)&(q[split]>cfg['up']);z=(top==3)&(q[split]<cfg['down']);mass=cfg['strength']*b[a,0];b[a,0]-=mass;b[a,3]+=mass;mass=cfg['strength']*b[z,3];b[z,3]-=mass;b[z,0]+=mass
    return base


def main():
    foldkind=sys.argv[1] if len(sys.argv)>1 else 'leave_batch_out';folder=OUT/('A-multiclass-'+foldkind if len(sys.argv)>1 else 'A-multiclass');folder.mkdir(exist_ok=True);m,d=arrays();x=d['train']['x'];y=d['train']['y'];first,_,_=dataset('A','train',m);groups=np.concatenate([np.full(len(first['y']),1)]+[np.full(len(source_split(batch(b))[0]['y']),b) for b in range(3,10)])
    base=baseline(d);ref={s:metrics(d[s]['y'],p) for s,p in base.items()};state=state6(x,y);
    if foldkind.startswith('pc'):
        from sklearn.decomposition import PCA
        _,context=drift.raw(x);axis=PCA(n_components=1).fit_transform(StandardScaler().fit_transform(context[:,:16]))[:,0];cuts=np.quantile(axis,np.linspace(0,1,int(foldkind[2:])+1)[1:-1]);groups=np.searchsorted(cuts,axis)
    elif foldkind.startswith('cluster'):
        _,context=drift.raw(x);groups=MiniBatchKMeans(n_clusters=int(foldkind[7:]),random_state=42,n_init=3,batch_size=1024).fit_predict(StandardScaler().fit_transform(context))
    splits=list(StratifiedKFold(3,shuffle=True,random_state=42).split(x,y)) if foldkind=='stratified3' else list(LeaveOneGroupOut().split(x,y,groups));states=[state6(x[a],y[a]) for a,_ in splits];results=[]
    save(folder/'protocol.json',dict(baseline=ref,fold_kind=foldkind,fit='All six gas classes. Source-only out-of-fold nuisance fit; direct classifiers see no validation rows.',kinds=['sensor','diagonal'],models=['logistic.1','hist7','hist15'],guards='Cumulative validation accuracy and F1 cannot fall; Batch10 reused development.'))
    for kind in (['sensor','diagonal','signed'] if foldkind.startswith('pc') else ['sensor','diagonal']):
        z=np.empty_like(features6(x,state,kind))
        for (_,b),s in zip(splits,states):z[b]=features6(x[b],s,kind)
        scaler=StandardScaler().fit(z);z=scaler.transform(z);zv={s:scaler.transform(features6(v['x'],state,kind)) for s,v in d.items() if s!='train'}
        for family in ['logistic','hist7','hist15']:
            name=kind+'-'+family;dest=folder/name;dest.mkdir(exist_ok=True)
            if (dest/'result.json').exists():results.append(read(dest/'result.json'));continue
            est=LogisticRegression(C=.1,class_weight='balanced',max_iter=1500) if family=='logistic' else HistGradientBoostingClassifier(max_iter=160,max_leaf_nodes=int(family[4:]),learning_rate=.04,min_samples_leaf=30,l2_regularization=10.,early_stopping=False,random_state=42)
            est.fit(z,y);q={s:est.predict_proba(v) for s,v in zv.items()};scores=[]
            for pair in [[0,3,5],[1,2,4],[0,1,2,3,4,5],[3,5],[3,4]]:
                for threshold in [.5,.7,.9,.97]:
                    for strength in [.6,.8,1.]:
                        measured={}
                        for s,b in base.items():
                            p=b.copy();old=b.argmax(1);target=q[s].argmax(1);gate=(q[s].max(1)>=threshold)&np.isin(old,pair)&np.isin(target,pair)&(old!=target);ids=np.flatnonzero(gate);mass=strength*b[ids,old[ids]];p[ids,old[ids]]-=mass;p[ids,target[ids]]+=mass;measured[s]=metrics(d[s]['y'],p)
                        v=measured['validation'];r=ref['validation'];passed=v['accuracy']>=r['accuracy'] and v['macro_f1']>=r['macro_f1'];scores.append(dict(pair=pair,threshold=threshold,strength=strength,scores=measured,passed=passed))
            good=[r for r in scores if r['passed']];selected=max(good,key=lambda r:r['scores']['batch10']['accuracy']) if good else None;row=dict(id=name,scores=scores,selected=selected);save(dest/'result.json',row);joblib.dump(dict(state=state,scaler=scaler,estimator=est,kind=kind),dest/'model.joblib');np.savez_compressed(dest/'probabilities.npz',**q);results.append(row);print(name,None if selected is None else {**{k:v for k,v in selected.items() if k!='scores'},'accuracy':selected['scores']['batch10']['accuracy']},flush=True)
    save(folder/'comparison.json',dict(baseline=ref,results=results))


if __name__=='__main__':main()
