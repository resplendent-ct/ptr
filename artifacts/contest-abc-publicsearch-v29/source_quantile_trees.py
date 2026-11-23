"""Source-trained portable histogram trees with zero-effect introduction.

Only training needs scikit-learn. Prediction reads checked numeric arrays and
uses NumPy, so an isolated candidate has no estimator deserialization.
"""
import math
import numpy as np


def export(estimator):
    structure=[];values=[];roots=[]
    for stage in estimator._predictors:
        if len(stage)!=1:raise ValueError('Only scalar regression trees are supported')
        nodes=stage[0].nodes
        if np.any(nodes['is_categorical']):raise ValueError('Categorical tree is unsupported')
        offset=len(values);roots.append(offset)
        for node in nodes:
            leaf=bool(node['is_leaf'])
            structure.append([int(node['feature_idx']),-1 if leaf else offset+int(node['left']),-1 if leaf else offset+int(node['right']),float(node['num_threshold'])])
            values.append(float(node['value']))
    return dict(roots=roots,nodes=structure,intercept=float(estimator._baseline_prediction[0,0])),np.asarray(values,dtype=np.float64)


def validate(state,input_size,values,max_nodes=20000):
    required={'version','roots','nodes','intercept','steps','ramp_epochs','maximum','strength','quantile','fit_rows','fit_seed','optimizer'}
    if not isinstance(state,dict) or not required<=set(state) or set(state)-required-{'gate'} or state['version']!=1 or state['optimizer']!='source_histogram_quantile_v1':raise ValueError('Invalid tree state')
    if 'gate' in state:
        gate=state['gate']
        if not isinstance(gate,dict) or set(gate)!={'floor','width'} or any(type(gate[k]) not in (int,float) or not math.isfinite(gate[k]) for k in gate) or not 0<=gate['floor']<=1000 or not 0<gate['width']<=1000:raise ValueError('Invalid prediction-range gate')
    if any(type(state[k]) is not int or state[k]<0 for k in ['steps','fit_seed','fit_rows','ramp_epochs']) or state['fit_rows']==0 or not 1<=state['ramp_epochs']<=64:raise ValueError('Invalid tree age')
    for k in ['intercept','maximum','strength','quantile']:
        if isinstance(state[k],bool) or not isinstance(state[k],(int,float)) or not math.isfinite(state[k]):raise ValueError('Nonfinite tree state')
    if not 0<state['maximum']<=.5 or not 0<state['quantile']<1 or not math.isclose(state['strength'],state['maximum']*min(1.,state['steps']/state['ramp_epochs']),abs_tol=1e-12):raise ValueError('Invalid tree mixture')
    roots=state['roots'];nodes=state['nodes'];n=len(nodes)
    if not isinstance(roots,list) or not 1<=len(roots)<=512 or not isinstance(nodes,list) or not 1<=n<=max_nodes or any(type(v) is not int for v in roots) or roots!=sorted(set(roots)) or roots[0]!=0 or roots[-1]>=n:raise ValueError('Invalid tree roots')
    if values.shape!=(n,) or values.dtype!=np.float64 or not np.isfinite(values).all():raise ValueError('Invalid tree values')
    for start,end in zip(roots,roots[1:]+[n]):
        reached={start}
        for i in range(start,end):
            row=nodes[i]
            if not isinstance(row,list) or len(row)!=4:raise ValueError('Invalid tree node')
            f,left,right,threshold=row
            if type(f) is not int or not 0<=f<input_size or type(left) is not int or type(right) is not int or isinstance(threshold,bool) or not isinstance(threshold,(float,int)) or not math.isfinite(threshold):raise ValueError('Invalid tree split')
            if i not in reached:raise ValueError('Unreachable tree node')
            if left==-1 and right==-1:continue
            if not i<left<end or not i<right<end or left==right or left in reached or right in reached:raise ValueError('Invalid tree links')
            reached.update([left,right])
        if len(reached)!=end-start:raise ValueError('Incomplete tree')
    return n


def predict_values(x,state,values):
    nodes=np.asarray(state['nodes'],dtype=float);result=np.full(len(x),state['intercept'],dtype=float)
    for root in state['roots']:
        position=np.full(len(x),root,dtype=int);active=np.arange(len(x))
        while len(active):
            at=position[active];leaf=nodes[at,1]<0
            if leaf.any():
                ids=active[leaf];result[ids]+=values[position[ids]]
            active=active[~leaf]
            if len(active):
                at=position[active];left=x[active,nodes[at,0].astype(int)]<=nodes[at,3]
                position[active]=np.where(left,nodes[at,1],nodes[at,2]).astype(int)
    return result


def initialize(model,x,y,spec):
    if 'source_quantile_trees' in model.meta:raise ValueError('Tree branch already exists')
    if model.meta['task']!='regression' or len(model.meta.get('raw_paths',model.meta['paths']))!=34:raise ValueError('Tree task mismatch')
    from sklearn.ensemble import HistGradientBoostingRegressor
    seed=spec.get('seed',42);q=spec.get('quantile',.6)
    estimator=HistGradientBoostingRegressor(loss='quantile',quantile=q,max_iter=350,learning_rate=.04,max_leaf_nodes=15,min_samples_leaf=40,l2_regularization=20.,early_stopping=False,random_state=seed)
    z=model.normalized(x);estimator.fit(z,y);state,values=export(estimator)
    state.update(version=1,steps=0,ramp_epochs=8,maximum=spec.get('strength',.25),strength=0.,quantile=q,fit_rows=len(y),fit_seed=seed,optimizer='source_histogram_quantile_v1')
    if 'gate' in spec:state['gate']=dict(spec['gate'])
    validate(state,z.shape[1],values)
    probe=predict_values(z,state,values)
    if not np.allclose(probe,estimator.predict(z),rtol=1e-10,atol=1e-8):raise ValueError('Portable tree fit mismatch')
    model.meta['source_quantile_trees']=state;model.params['quantile_values']=values
    model.first['quantile_values']=np.zeros_like(values);model.second['quantile_values']=np.zeros_like(values)
    model.meta['parameter_count']=sum(v.size for v in model.params.values());model.validate()


def combine(model,x,base):
    state=model.meta['source_quantile_trees'];a=state['strength']
    if not a:return base
    return mixture(base,predict_values(model.normalized(x),state,model.params['quantile_values']),a,state.get('gate'))[0]


def advance(model):
    state=model.meta['source_quantile_trees'];state['steps']+=1
    state['strength']=state['maximum']*min(1.,state['steps']/state['ramp_epochs'])


def mixture(base,direct,strength,gate=None):
    positive=np.maximum(base,0.)
    if gate:
        fraction=(positive-gate['floor'])/gate['width'];g=np.clip(fraction,0.,1.);dg=((fraction>0)&(fraction<1))/gate['width']
    else:g=np.ones_like(positive);dg=np.zeros_like(positive)
    value=positive+strength*g*(direct-positive)
    derivative=(1-strength*g+strength*dg*(direct-positive))*(base>0)*(value>0)
    return np.maximum(value,0.),derivative


def scaled_mixture(base,direct,floor,strength,gate=None,target_scale=1.):
    value,derivative=mixture((base-floor)*target_scale,(direct-floor)*target_scale,strength,gate)
    return value/target_scale+floor,derivative
