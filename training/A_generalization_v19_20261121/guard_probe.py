"""Diagnose unnormalized binary kernel-head suppression outside source support."""
from diagnose import *

def replace_binary(base,q,gate=None):
    p=base.copy();ids=np.flatnonzero(base.argmax(1)==5) if gate is None else np.flatnonzero(gate)
    q=np.clip(q[ids],1e-5,1-1e-5);other=p[ids,:5];other/=np.maximum(other.sum(1,keepdims=True),1e-300)
    p[ids,:5]=(1-q[:,None])*other;p[ids,5]=q
    return p

def run():
    out=OUT/'guard-probes.json'
    if out.exists():raise FileExistsError(out)
    m,d,files=load();t=m.meta['gas_experts']['toluene_coef'];centers=np.asarray(t['centers'])
    K=kernel(centers,centers,t['gamma']);constant=np.linalg.solve(K.T@K+t['alpha']*K+1e-8*np.eye(len(K)),K.T@np.ones(len(K)))
    save(OUT/'guard-protocol.json',dict(created_at=datetime.now(timezone.utc).isoformat(),source_only_constant_fit=True,
        alternatives=['constant-normalized-binary','source-max-kernel-reliability','source-density-reliability','normalized-binary-plus-kinetics'],
        thresholds=[.05,.2,.5,.8],kinetics_weights=[.1,.2,.3],feature_probe='kinetics-g0.5-a1.0',old_and_new_are_development=True,sealed_test_scored=False))
    raw={};predictions={};summary={};zsource=(gas_experts.raw(d['source']['x'],'log')-t['mean'])/t['scale']
    source_k=kernel(zsource,centers,t['gamma']);np.fill_diagonal(source_k,0.)
    max_ref=float(np.quantile(source_k.max(1),.05));density_ref=float(np.quantile(source_k.mean(1),.05))
    no=copy.deepcopy(m);no.meta['gas_experts']['toluene_coef']['strength']=0.
    for split in ['old','new']:
        x=d[split]['x'];base=no.predict(x);original=m.predict(x);phi=gas_experts.features(x,t);q=phi@m.params['toluene_coef'][:,0];den=phi@constant
        raw[split]=dict(base=base,original=original,q=q,den=den,max_kernel=phi.max(1),density=phi.mean(1))
        summary[split]={str(cls):dict(rows=int((d[split]['y']==cls).sum()),base_toluene=int(((base.argmax(1)==5)&(d[split]['y']==cls)).sum()),suppressed=int(((base.argmax(1)==5)&(original.argmax(1)!=5)&(d[split]['y']==cls)).sum()),median_raw_q=float(np.median(q[d[split]['y']==cls])),median_constant_support=float(np.median(den[d[split]['y']==cls])),median_max_kernel=float(np.median(phi.max(1)[d[split]['y']==cls]))) for cls in range(6)}
    records=[]
    def add(name,pred):
        predictions.update({name+'__'+k:v for k,v in pred.items()})
        records.append(dict(id=name,metrics={k:score(d[k]['y'],v) for k,v in pred.items()}))
    normalized={k:replace_binary(v['base'],v['q']/np.maximum(v['den'],1e-5)) for k,v in raw.items()}
    add('constant-normalized',normalized)
    for threshold in [.05,.2,.5,.8]:
        for method,ref in [('max_kernel',max_ref),('density',density_ref)]:
            pred={}
            for k,v in raw.items():
                alpha=np.clip(v[method]/(ref*threshold),0.,1.)
                p=v['base'][:,5];q=np.clip(v['q'],1e-5,1-1e-5);logit=(1-alpha)*np.log(np.maximum(p,1e-12)/np.maximum(1-p,1e-12))+alpha*np.log(q/(1-q))
                value=1/(1+np.exp(-np.clip(logit,-700,700)))
                pred[k]=replace_binary(v['base'],value)
            add(f'{method}-{threshold}',pred)
    with np.load(OUT/'diagnostic-predictions.npz') as allp:
        for w in [.1,.2,.3]:add(f'normalized-kinetics-{w}',{k:(1-w)*normalized[k]+w*allp['kinetics-g0.5-a1.0__'+k] for k in raw})
    save(out,dict(source_reference=dict(max_kernel=max_ref,density=density_ref),support_summary=summary,probes=records))
    np.savez_compressed(OUT/'guard-predictions.npz',**predictions)
    print('SUPPORT',json.dumps(summary))
    print('RESULTS',json.dumps([{k:v for k,v in r.items() if k!='metrics'}|{'metrics':{s:{k:m[k] for k in ('macro_f1','accuracy')} for s,m in r['metrics'].items()}} for r in records]))

if __name__=='__main__':run()
