"""Regularized source-label updates to inherited C recovery-tree leaves."""
import hashlib
import numpy as np

def refine(model,x,y):
    from scipy.sparse import csr_matrix
    from scipy.sparse.linalg import lsqr
    from threadpoolctl import threadpool_limits
    from c_source_refinement import leaf_indices
    import source_score_expert as expert
    s=model.meta['source_score_expert']
    if s['dataset']!='C' or s['amount']!=0 or s.get('refinement'):raise ValueError('Refinement requires new inactive C expert')
    rng=np.random.default_rng(624101);features=[];teachers=[];weights=[]
    sensors=model.meta['source_support_guard']['condition']['sensor_indices'];scale=x.std(0)
    for magnitude in (.004,.025,.12,.5):
        for kind in ('gain','offset'):
            ids=rng.choice(len(y),min(8192,len(y)),replace=False);raw=x[ids];clean=model.predict(raw);q=raw.copy()
            change=rng.uniform(-1,1,(len(raw),len(sensors)))
            if kind=='gain':q[:,sensors]*=np.exp(change*magnitude)
            else:q[:,sensors]+=change*magnitude*scale[sensors]
            p=model.predict(q);f,a=expert.features('C',model,q,p,None);use=a>.95
            features.append(f[use]);teachers.append((clean-p)[use]);weights.append(np.full(int(sum(use)),.035/(magnitude+.01)))
    f=np.concatenate(features);target=np.concatenate(teachers);weight=np.concatenate(weights)
    ids=rng.choice(len(f),min(32768,len(f)),replace=False);f=np.ascontiguousarray(f[ids]);target=target[ids];weight=np.sqrt(weight[ids])
    forest=s['forest'];old=model.params['score_expert_values'];leaves=leaf_indices(f,forest).T;nr,nt=leaves.shape
    design=csr_matrix((np.ones(leaves.size),leaves.reshape(-1),np.arange(0,leaves.size+1,nt)),shape=(nr,len(old)))
    residual=target-forest['intercept']-design@old;weighted=design.multiply(weight[:,None]).tocsr()
    with threadpool_limits(limits=1):solution=lsqr(weighted,weight*residual,damp=100.,atol=1e-6,btol=1e-6,iter_lim=50)
    updated=old+.5*solution[0]
    if not np.isfinite(updated).all():raise ValueError('Nonfinite leaf update')
    model.params['score_expert_values']=updated
    proof=dict(version=2,seed=624101,source_seed=624101,rows=len(ids),label_mix=0.,ridge=10000.,strength=.5,iterations=int(solution[2]),source_sha256=hashlib.sha256(f.tobytes()+target.tobytes()+weight.tobytes()).hexdigest(),loss='weighted_source_restoration_least_squares')
    s['refinement']=proof;s['target']='source_restoration_refined_clean_prediction';model.validate();return proof

def validate(state):
    r=state.get('refinement')
    if r is None:return
    fields={'version','seed','source_seed','rows','label_mix','ridge','strength','iterations','source_sha256','loss'}
    if set(r)!=fields or state['dataset']!='C':raise ValueError('Invalid leaf refinement')
    if r['version']==1:
        valid=state['target']=='source_label_refined_clean_prediction' and r['seed']==620901 and r['source_seed']==620103 and r['label_mix']==.25 and r['ridge']==100. and r['strength']==.25 and r['loss']=='regularized_source_residual_least_squares'
    elif r['version']==2:
        valid=state['target']=='source_restoration_refined_clean_prediction' and r['seed']==624101 and r['source_seed']==624101 and r['label_mix']==0. and r['ridge']==10000. and r['strength']==.5 and r['loss']=='weighted_source_restoration_least_squares'
    else:valid=False
    if not valid:raise ValueError('Invalid leaf refinement settings')
    if type(r['rows']) is not int or not 512<=r['rows']<=32768 or type(r['iterations']) is not int or not 1<=r['iterations']<=50 or len(r['source_sha256'])!=64:raise ValueError('Invalid leaf source proof')
