"""Source-trained gas pair bank with anonymous domain cross-fitting.

The new bank is fitted only on the current source projection. Its initial
mixture is zero. The inherited network continues its original supervised
objective while this independently fitted bank ramps into the ensemble.
"""
import math
import numpy as np
from gas_conditional_drift import raw
from source_quantile_trees import export,validate as validate_tree

NAMES=('pairbank_coef','pairbank_variance','pairbank_values')
RECIPES=[([0,3],'diagonal',.9,.1,.6,160,True),([3,4],'signed',.9,.1,.6,180,False),
         ([0,5],'signed',.7,.3,.6,180,False),([1,4],'diagonal',.7,.3,.6,180,False),
         ([3,5],'signed',.9,.1,.8,180,False)]


def fit_state(x,y):
    s,c=raw(x);sm=s.mean(0);ss=s.std(0);ss[ss<1e-10]=1.;cm=c.mean(0);cs=c.std(0);cs[cs<1e-10]=1.;s=(s-sm)/ss;c=np.c_[(c-cm)/cs,np.ones(len(c))];coefs=[];variances=[]
    for cls in range(6):
        q=c[y==cls];z=s[y==cls]
        if len(z)<8:raise ValueError('Insufficient source gas class in cross-fit fold')
        reg=np.eye(q.shape[1]);reg[-1,-1]=0.;coef=np.linalg.solve(q.T@q+reg,q.T@z);r=z-q@coef;coefs.append(coef);variances.append(np.maximum(r.var(0),.01))
    return dict(sm=sm,ss=ss,cm=cm,cs=cs,coef=np.asarray(coefs),variance=np.asarray(variances))


def transform(x,state,pair,kind):
    s,c=raw(x);s=(s-state['sm'])/state['ss'];c=np.c_[(c-state['cm'])/state['cs'],np.ones(len(c))];r=np.stack([s-c@state['coef'][k] for k in pair],1)/np.sqrt(np.asarray(state['variance'])[pair])[None]
    return (np.tanh(r/3.) if kind=='signed' else np.log1p(r*r)).reshape(len(x),224)


def tree_logits(x,head,values):
    nodes=np.asarray(head['nodes']);result=np.empty(len(x));roots=np.asarray(head['roots'],dtype=int)
    for start in range(0,len(x),256):
        q=x[start:start+256];pos=np.broadcast_to(roots,(len(q),len(roots))).copy();rows=np.arange(len(q))[:,None]
        for _ in range(len(nodes)):
            at=nodes[pos];active=at[:,:,1]>=0
            if not active.any():break
            left=q[rows,at[:,:,0].astype(int)]<=at[:,:,3]
            pos=np.where(active,np.where(left,at[:,:,1],at[:,:,2]).astype(int),pos)
        else:raise ValueError('Tree traversal did not terminate')
        result[start:start+256]=head['intercept']+values[pos].sum(1)
    return result


def validate(model):
    s=model.meta['source_gas_pairs'];required={'version','steps','ramp_epochs','fit_rows','folds','sm','ss','cm','cs','heads'}
    if not isinstance(s,dict) or set(s)!=required or s['version']!=1 or s['folds'] not in ('source_pca4','source_stratified3'):raise ValueError('Invalid gas bank schema')
    if any(type(s[k]) is not int or s[k]<0 for k in ('steps','ramp_epochs','fit_rows')) or not 1<=s['ramp_epochs']<=64 or s['fit_rows']<48:raise ValueError('Invalid gas bank age')
    for k,n in [('sm',112),('ss',112),('cm',17),('cs',17)]:
        a=np.asarray(s[k],dtype=float)
        if a.shape!=(n,) or not np.isfinite(a).all() or (k in ('ss','cs') and np.any(a<=0)):raise ValueError('Invalid gas bank normalization')
    if not isinstance(s['heads'],list) or len(s['heads'])!=len(RECIPES):raise ValueError('Invalid gas bank heads')
    offset=0
    for h,recipe in zip(s['heads'],RECIPES):
        if set(h)!={'pair','kind','up','down','maximum','mean','scale','roots','nodes','intercept','offset','count'}:raise ValueError('Invalid gas pair head')
        pair,kind,up,down,maximum,_,_=recipe
        if h['pair']!=pair or h['kind']!=kind or h['up']!=up or h['down']!=down or h['maximum']!=maximum or type(h['offset']) is not int or h['offset']!=offset or type(h['count']) is not int or h['count']<1:raise ValueError('Gas pair recipe mismatch')
        for k in ('mean','scale'):
            a=np.asarray(h[k],dtype=float)
            if a.shape!=(224,) or not np.isfinite(a).all() or (k=='scale' and np.any(a<=0)):raise ValueError('Invalid gas pair scaler')
        # Shared numerical-tree validator; mixture bookkeeping is validated above.
        tree={k:h[k] for k in ('roots','nodes','intercept')};tree.update(version=1,steps=0,ramp_epochs=8,maximum=.5,strength=0.,quantile=.5,fit_rows=s['fit_rows'],fit_seed=42,optimizer='source_histogram_quantile_v1')
        validate_tree(tree,224,model.params['pairbank_values'][offset:offset+h['count']]);offset+=h['count']
    if np.any(model.params['pairbank_variance']<=0):raise ValueError('Invalid gas bank variance')
    return dict(pairbank_coef=(6,18,112),pairbank_variance=(6,112),pairbank_values=(offset,))


def initialize(model,x,y,spec):
    if model.meta.get('source_gas_pairs'):raise ValueError('Gas bank already exists')
    if len(model.meta['classes'])!=6 or x.shape[1]!=128:raise ValueError('Gas bank input schema differs')
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.model_selection import LeaveOneGroupOut,StratifiedKFold
    from sklearn.ensemble import HistGradientBoostingClassifier
    fitted=fit_state(x,y);_,context=raw(x);axis=PCA(n_components=1).fit_transform(StandardScaler().fit_transform(context[:,:16]))[:,0];groups=np.searchsorted(np.quantile(axis,[.25,.5,.75]),axis);splits=list(LeaveOneGroupOut().split(x,y,groups));folds='source_pca4'
    if any(any((y[a]==cls).sum()<8 for cls in range(6)) for a,_ in splits):splits=list(StratifiedKFold(3,shuffle=True,random_state=42).split(x,y));folds='source_stratified3'
    foldstates=[fit_state(x[a],y[a]) for a,_ in splits];state=dict(version=1,steps=0,ramp_epochs=8,fit_rows=len(y),folds=folds,heads=[],**{k:fitted[k].tolist() for k in ('sm','ss','cm','cs')});all_values=[];offset=0
    for pair,kind,up,down,maximum,iterations,standardize in RECIPES:
        z=np.empty((len(x),224))
        for (_,b),f in zip(splits,foldstates):z[b]=transform(x[b],f,pair,kind)
        use=np.isin(y,pair);mean=z[use].mean(0) if standardize else np.zeros(224);scale=z[use].std(0) if standardize else np.ones(224);scale[scale<1e-12]=1.;features=(z[use]-mean)/scale
        est=HistGradientBoostingClassifier(max_iter=iterations,max_leaf_nodes=15,learning_rate=.04,min_samples_leaf=30,l2_regularization=10.,early_stopping=False,random_state=42).fit(features,(y[use]==pair[1]).astype(int));head,values=export(est);head.update(pair=pair,kind=kind,up=up,down=down,maximum=maximum,mean=mean.tolist(),scale=scale.tolist(),offset=offset,count=len(values));probe=tree_logits(features[:256],head,values)
        if not np.allclose(probe,est.decision_function(features[:256]),rtol=1e-10,atol=1e-8):raise ValueError('Portable gas tree export differs')
        state['heads'].append(head);all_values.append(values);offset+=len(values)
    model.meta['source_gas_pairs']=state
    for name,value in zip(NAMES,[fitted['coef'],fitted['variance'],np.concatenate(all_values)]):model.params[name]=value;model.first[name]=np.zeros_like(value);model.second[name]=np.zeros_like(value)
    model.meta['parameter_count']=sum(v.size for v in model.params.values());model.validate()


def predict(model,x,base):
    s=model.meta['source_gas_pairs'];fraction=min(1.,s['steps']/s['ramp_epochs'])
    if not fraction:return base
    state={k:np.asarray(s[k]) for k in ('sm','ss','cm','cs')};state.update(coef=model.params['pairbank_coef'],variance=model.params['pairbank_variance']);p=base.copy()
    for h in s['heads']:
        z=(transform(x,state,h['pair'],h['kind'])-h['mean'])/h['scale'];values=model.params['pairbank_values'][h['offset']:h['offset']+h['count']];logit=tree_logits(z,h,values);q=1/(1+np.exp(-np.clip(logit,-700,700)));pair=h['pair'];top=p.argmax(1);a=(top==pair[0])&(q>h['up']);b=(top==pair[1])&(q<h['down']);strength=fraction*h['maximum'];mass=strength*p[a,pair[0]];p[a,pair[0]]-=mass;p[a,pair[1]]+=mass;mass=strength*p[b,pair[1]];p[b,pair[1]]-=mass;p[b,pair[0]]+=mass
    return p


def advance(model):model.meta['source_gas_pairs']['steps']+=1
