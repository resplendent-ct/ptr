"""Bounded development comparison of complementary source-trained heads."""
from source_probes import *
def run():
    dest=OUT/'ensemble-probes.json'
    if dest.exists():raise FileExistsError(dest)
    model=app.backend('A').load(PARENT);d={k:data(k,model) for k in ['old','new']};base={k:model.predict(v['x']) for k,v in d.items()}
    static=['normalized-C1.0-g1.0','normalized-C1.0-g4.0'];dynamic=['split_pattern-C1.0-g0.25','split_kinetics-C1.0-g0.25']
    weights=[(.5,.25,.25),(.4,.4,.2),(.4,.3,.3),(.3,.4,.3),(.25,.5,.25),(.25,.25,.5)]
    save(OUT/'ensemble-protocol.json',dict(static=static,dynamic=dynamic,weights=weights,source_only_heads=True,target_fit=False,development_selection=True,sealed_test_scored=False))
    rows=[];predictions={}
    with np.load(OUT/'margin-predictions.npz') as pool:
        for a in static:
            for b in dynamic:
                for i,w in enumerate(weights):
                    name=f'{a}__{b}__w{i}';p={s:w[0]*base[s]+w[1]*pool[a+'__'+s]+w[2]*pool[b+'__'+s] for s in d}
                    rows.append(dict(id=name,static=a,dynamic=b,weights=w,metrics={s:score(d[s]['y'],v) for s,v in p.items()}));predictions.update({name+'__'+s:v for s,v in p.items()})
    save(dest,dict(probes=rows));np.savez_compressed(OUT/'ensemble-predictions.npz',**predictions)
    print(json.dumps([dict(id=r['id'],weights=r['weights'],scores={s:[m['macro_f1'],m['accuracy']] for s,m in r['metrics'].items()}) for r in sorted(rows,key=lambda r:-r['metrics']['new']['accuracy'])[:8]],indent=2))
if __name__=='__main__':run()
