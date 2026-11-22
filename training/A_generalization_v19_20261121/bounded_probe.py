"""Bound a noisy binary specialist's likelihood ratio before posterior fusion."""
from guard_probe import *
def run():
    dest=OUT/'bounded-probes.json'
    if dest.exists():raise FileExistsError(dest)
    m,d,_=load();t=m.meta['gas_experts']['toluene_coef'];prior=float((d['source']['y']==5).mean());ref=read(OUT/'route-probes.json')['source_support_reference']
    save(OUT/'bounded-protocol.json',dict(shapes=[.2,.4],likelihood_ratio_caps=[1.5,2.,3.],odds_weight=4.,support_factor=.8,width=0.,source_only_fit=True,development_selection=True,sealed_test_scored=False))
    parent={s:m.predict(d[s]['x']) for s in ['old','new']};rows=[]
    for shape in [.2,.4]:
        no=copy.deepcopy(m);no.meta['gas_experts']['shape_coef']['strength']=shape;no.meta['gas_experts']['toluene_coef']['strength']=0.
        data={}
        for split in parent:
            x=d[split]['x'];base=no.predict(x);phi=gas_experts.features(x,t);q=np.clip((phi@m.params['toluene_coef'])[:,0],1e-5,1-1e-5)
            data[split]=(base,np.log(q/(1-q))-np.log(prior/(1-prior)),phi.max(1)<.8*ref)
        for cap in [1.5,2.,3.]:
            p={}
            for split,(base,evidence,gate) in data.items():
                b=np.clip(base[:,5],1e-12,1-1e-12);z=np.log(b/(1-b))+4*np.clip(evidence,-np.log(cap),np.log(cap));v=1/(1+np.exp(-np.clip(z,-700,700)))
                proposal=replace_binary(base,v,np.ones(len(base),bool));p[split]=np.where(gate[:,None],proposal,parent[split])
            rows.append(dict(shape=shape,cap=cap,metrics={s:score(d[s]['y'],v) for s,v in p.items()}))
    save(dest,dict(probes=rows));print(json.dumps([dict(shape=r['shape'],cap=r['cap'],scores={s:[v['macro_f1'],v['accuracy']] for s,v in r['metrics'].items()}) for r in rows],indent=2))
if __name__=='__main__':run()
