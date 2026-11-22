"""Train a pair classifier on out-of-batch conditional-response residuals."""
from a_data import *
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold,LeaveOneGroupOut
from sklearn.cluster import MiniBatchKMeans
from scipy.special import expit
import joblib
import gas_conditional_drift as drift


def fit_state(x,y):
    s,c=drift.raw(x);sm=s.mean(0);ss=s.std(0);ss[ss<1e-10]=1.;cm=c.mean(0);cs=c.std(0);cs[cs<1e-10]=1.;s=(s-sm)/ss;c=np.c_[(c-cm)/cs,np.ones(len(c))];coefs=[];variances=[]
    for cls in [0,3]:
        q=c[y==cls];z=s[y==cls];reg=np.eye(q.shape[1]);reg[-1,-1]=0.;coef=np.linalg.solve(q.T@q+reg,q.T@z);r=z-q@coef;coefs.append(coef);variances.append(np.maximum(r.var(0),.01))
    return dict(sm=sm,ss=ss,cm=cm,cs=cs,coef=np.array(coefs),variance=np.array(variances))


def transform(x,state,kind):
    s,c=drift.raw(x);s=(s-state['sm'])/state['ss'];c=np.c_[(c-state['cm'])/state['cs'],np.ones(len(c))];r=np.stack([s-c@coef for coef in state['coef']],axis=1)
    normalized=r/np.sqrt(state['variance'])[None];squared=normalized**2
    if kind=='sensor':
        r0=squared[:,:,:96].reshape(-1,2,16,6).mean(3);r1=squared[:,:,96:];energy=np.concatenate([r0,r1],axis=2);return np.c_[np.log1p(energy[:,0]),np.log1p(energy[:,1]),np.log1p(energy[:,0])-np.log1p(energy[:,1])]
    if kind=='diagonal':return np.c_[np.log1p(squared[:,0]),np.log1p(squared[:,1])]
    return np.c_[np.tanh(normalized[:,0]/3.),np.tanh(normalized[:,1]/3.)]


def main():
    folder=OUT/'A-crossfit-pair';folder.mkdir(exist_ok=True);_,d=arrays();cp=ROOT/read(ROOT/'output/compensation_v25_20261122/A-joint-continuation/comparison.json')['selected_checkpoint'];m=app.backend('A').load(cp)
    x=d['train']['x'];y=d['train']['y'];first,_,_=dataset('A','train',m);groups=np.concatenate([np.full(len(first['y']),1)]+[np.full(len(source_split(batch(b))[0]['y']),b) for b in range(3,10)])
    assert len(groups)==len(y);base={s:m.predict(v['x']) for s,v in d.items() if s!='train'};baseline={s:metrics(d[s]['y'],p) for s,p in base.items()};state=fit_state(x,y);results=[]
    save(folder/'protocol.json',dict(source_rows=len(y),baseline=baseline,fit='Pair classifiers fit only source labels with out-of-fold nuisance predictions; leave-one-source-batch-out is included. Batch10 only reused development.',folds=['stratified3','leave_batch_out'],views=['sensor','diagonal','signed'],models=['logistic-C.01/.1/1','hist-leaves7/15'],strengths=[.25,.5,.75,1.]))
    folds=sys.argv[1:] or ['stratified3','leave_batch_out']
    for foldkind in folds:
        if foldkind.startswith('domain'):
            _,context=drift.raw(x);context=context[:,:16].copy()
            for cls in range(6):context[y==cls]-=context[y==cls].mean(0)
            context=StandardScaler().fit_transform(context);source_groups=MiniBatchKMeans(n_clusters=int(foldkind[6:]),random_state=42,n_init=3,batch_size=1024).fit_predict(context)
        elif foldkind.startswith('pc'):
            from sklearn.decomposition import PCA
            _,context=drift.raw(x);axis=PCA(n_components=1).fit_transform(StandardScaler().fit_transform(context[:,:16]))[:,0];cuts=np.quantile(axis,np.linspace(0,1,int(foldkind[2:])+1)[1:-1]);source_groups=np.searchsorted(cuts,axis)
        elif foldkind.startswith('cluster'):
            _,context=drift.raw(x);context=StandardScaler().fit_transform(context);source_groups=MiniBatchKMeans(n_clusters=int(foldkind[7:]),random_state=42,n_init=3,batch_size=1024).fit_predict(context)
        else:source_groups=groups
        splits=list(StratifiedKFold(3,shuffle=True,random_state=42).split(x,y)) if foldkind=='stratified3' else list(LeaveOneGroupOut().split(x,y,source_groups))
        fold_states=[fit_state(x[fit],y[fit]) for fit,_ in splits]
        for kind in (['diagonal','signed'] if foldkind.startswith(('domain','pc')) else ['sensor','diagonal','signed']):
            z=np.empty_like(transform(x,state,kind))
            for (_,valid),f in zip(splits,fold_states):z[valid]=transform(x[valid],f,kind)
            use=np.isin(y,[0,3]);sc=StandardScaler().fit(z[use]);zt=sc.transform(z[use]);yy=(y[use]==3).astype(int);zv={s:sc.transform(transform(v['x'],state,kind)) for s,v in d.items() if s!='train'}
            configs=[dict(family='logistic',C=c) for c in [.01,.1,1.]]+[dict(family='hist',leaves=n) for n in [7,15]]
            if foldkind.startswith(('domain','pc')):configs=[dict(family='logistic',C=.1),dict(family='hist',leaves=15)]
            for cfg in configs:
                name=foldkind+'-'+kind+'-'+'-'.join(str(v) for v in cfg.values());dest=folder/name;dest.mkdir(exist_ok=True)
                if (dest/'result.json').exists():results.append(read(dest/'result.json'));continue
                estimator=(LogisticRegression(C=cfg['C'],class_weight='balanced',max_iter=2000) if cfg['family']=='logistic' else HistGradientBoostingClassifier(max_iter=160,learning_rate=.04,max_leaf_nodes=cfg['leaves'],min_samples_leaf=30,l2_regularization=10.,early_stopping=False,random_state=42))
                estimator.fit(zt,yy);q={s:estimator.predict_proba(v)[:,1] for s,v in zv.items()};scores=[]
                for a in [.25,.5,.75,1.]:
                    measured={}
                    for split,b in base.items():
                        pred=b.copy();mask=np.isin(b.argmax(1),[0,3]);mass=b[mask,0]+b[mask,3];target=np.c_[1-q[split][mask],q[split][mask]]*mass[:,None]
                        pred[np.ix_(np.flatnonzero(mask),[0,3])]=(1-a)*b[np.ix_(np.flatnonzero(mask),[0,3])]+a*target;measured[split]=metrics(d[split]['y'],pred)
                    v=measured['validation'];b=baseline['validation'];passed=v['accuracy']>=b['accuracy'] and v['macro_f1']>=b['macro_f1'];scores.append(dict(strength=a,scores=measured,validation_preserved=passed))
                eligible=[r for r in scores if r['validation_preserved']];selected=max(eligible,key=lambda r:r['scores']['batch10']['accuracy']) if eligible else None
                joblib.dump(dict(state=state,scaler=sc,estimator=estimator,kind=kind),dest/'model.joblib');np.savez_compressed(dest/'probabilities.npz',**q);r=dict(id=name,config=cfg,scores=scores,selected=selected);save(dest/'result.json',r);results.append(r);print(name,None if selected is None else (selected['scores']['batch10']['accuracy'],selected['scores']['batch10']['acetaldehyde_recall']),flush=True)
    ranked=sorted([r for r in results if r['selected']],key=lambda r:-r['selected']['scores']['batch10']['accuracy']);save(folder/('comparison-'+('-'.join(folds))+'.json' if len(sys.argv)>1 else 'comparison.json'),dict(baseline=baseline,results=results,ranked=ranked))

if __name__=='__main__':main()
