"""Preserve inherited predictions in well-supported source regions."""
from source_probes import *
import gas_support_guard

def run():
    dest=OUT/'support-probes.json'
    if dest.exists():raise FileExistsError(dest)
    model=app.backend('A').load(PARENT);d={s:data(s,model) for s in ['old','new']};base={s:model.predict(v['x']) for s,v in d.items()};state=model.meta['gas_experts']['toluene_coef']
    import gas_experts
    support={s:gas_experts.features(v['x'],state).max(1) for s,v in d.items()};ref=model.meta['gas_support_guard']['source_reference']
    names=['normalized-shrink0.1-C10.0__split_kinetics-C1.0-g0.25__w4','normalized-shrink0.1-C10.0__split_kinetics-C1.0-g0.25__w3']
    save(OUT/'support-protocol.json',dict(proposals=names,cutoff_factors=[.8,.85,.9],widths=[0.,.05],reference_from_source=ref,source_only_fit=True,development_selection=True,sealed_test_scored=False))
    rows=[];arrays={}
    with np.load(OUT/'metric-ensemble-predictions.npz') as pool:
        for proposal in names:
            for factor in [.8,.85,.9]:
                for width in [0.,.05]:
                    p={}
                    for s in d:
                        a=(support[s]<ref*factor).astype(float) if width==0 else np.clip((ref*factor-support[s])/width,0,1)
                        p[s]=(1-a[:,None])*base[s]+a[:,None]*pool[proposal+'__'+s]
                    name=f'{proposal}-cut{factor}-width{width}';rows.append(dict(id=name,proposal=proposal,cutoff_factor=factor,width=width,metrics={s:score(d[s]['y'],v) for s,v in p.items()}));arrays.update({name+'__'+s:v for s,v in p.items()})
    save(dest,dict(probes=rows));np.savez_compressed(OUT/'support-predictions.npz',**arrays)
    print(json.dumps([dict(id=r['id'],scores={s:[v['macro_f1'],v['accuracy']] for s,v in r['metrics'].items()}) for r in sorted(rows,key=lambda r:-r['metrics']['new']['accuracy'])],indent=2))
if __name__=='__main__':run()
