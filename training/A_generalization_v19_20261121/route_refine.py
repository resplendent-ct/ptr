"""Bounded development refinement of source-support transition; no data fitting."""
from guard_probe import *
def run():
    dest=OUT/'route-refinement.json'
    if dest.exists():raise FileExistsError(dest)
    m,d,_=load();reference=read(OUT/'route-probes.json')['source_support_reference']
    save(OUT/'route-refinement-protocol.json',dict(cutoff_factors=[.70,.75,.80],widths=[0.,.05],shapes=[.2,.4],odds_weight=4.,source_reference=reference,source_only_fit=True,old_and_new_are_development=True,sealed_test_scored=False))
    parent={k:m.predict(d[k]['x']) for k in ['old','new']};support={k:gas_experts.features(d[k]['x'],m.meta['gas_experts']['toluene_coef']).max(1) for k in parent};rows=[]
    with np.load(OUT/'odds-predictions.npz') as pool:
        for shape in [.2,.4]:
            name=f'shape{shape}-w4.0-all'
            for factor in [.70,.75,.80]:
                for width in [0.,.05]:
                    p={}
                    for split in parent:
                        a=(support[split]<factor*reference).astype(float) if not width else np.clip((factor*reference-support[split])/width,0,1)
                        p[split]=parent[split]*(1-a[:,None])+pool[name+'__'+split]*a[:,None]
                    rows.append(dict(shape_strength=shape,factor=factor,width=width,metrics={k:score(d[k]['y'],v) for k,v in p.items()}))
    save(dest,dict(probes=rows));print(json.dumps([{k:v for k,v in r.items() if k!='metrics'}|{'scores':{s:[v['macro_f1'],v['accuracy']] for s,v in r['metrics'].items()}} for r in rows],indent=2))
if __name__=='__main__':run()
