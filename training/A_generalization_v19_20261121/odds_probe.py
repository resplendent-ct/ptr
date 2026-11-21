"""Use a binary expert as likelihood evidence rather than overwriting a posterior."""
from guard_probe import *

def run():
    dest=OUT/'odds-probes.json'
    if dest.exists():raise FileExistsError(dest)
    m,d,files=load();t=m.meta['gas_experts']['toluene_coef'];prior=float((d['source']['y']==5).mean())
    save(OUT/'odds-protocol.json',dict(created_at=datetime.now(timezone.utc).isoformat(),source_prior=prior,
        method='logit(updated_toluene)=logit(before_binary_head)+weight*(logit(binary_source_head)-logit(source_prior))',
        weights=[.5,1.,2.,4.],gates=['base_toluene','all'],shape_strength=[.4,.2],
        fixed_source_only_parameters=True,old_and_new_development_selection=True,sealed_test_scored=False))
    predictions={};records=[]
    for shape_strength in [.4,.2]:
        no=copy.deepcopy(m);no.meta['gas_experts']['toluene_coef']['strength']=0.;no.meta['gas_experts']['shape_coef']['strength']=shape_strength
        raw={}
        for split in ['old','new']:
            x=d[split]['x'];base=no.predict(x);q=np.clip((gas_experts.features(x,t)@m.params['toluene_coef'])[:,0],1e-5,1-1e-5)
            raw[split]=(base,q)
        for weight in [.5,1.,2.,4.]:
            for gate in ['base_toluene','all']:
                preds={}
                for split,(base,q) in raw.items():
                    b=np.clip(base[:,5],1e-12,1-1e-12)
                    z=np.log(b/(1-b))+weight*(np.log(q/(1-q))-np.log(prior/(1-prior)))
                    v=1/(1+np.exp(-np.clip(z,-700,700)))
                    preds[split]=replace_binary(base,v,None if gate=='base_toluene' else np.ones(len(base),bool))
                name=f'shape{shape_strength}-w{weight}-{gate}'
                predictions.update({name+'__'+k:p for k,p in preds.items()})
                records.append(dict(id=name,shape_strength=shape_strength,weight=weight,gate=gate,metrics={k:score(d[k]['y'],p) for k,p in preds.items()}))
    np.savez_compressed(OUT/'odds-predictions.npz',**predictions)
    save(dest,dict(source_prior=prior,probes=records))
    print(json.dumps([{k:v for k,v in r.items() if k!='metrics'}|{'metrics':{s:{k:m[k] for k in ('macro_f1','accuracy')} for s,m in r['metrics'].items()}} for r in sorted(records,key=lambda r:-r['metrics']['new']['macro_f1'])],indent=2))

if __name__=='__main__':run()
