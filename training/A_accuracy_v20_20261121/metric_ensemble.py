from source_probes import *
def run():
    dest=OUT/'metric-ensemble.json'
    if dest.exists():raise FileExistsError(dest)
    m=app.backend('A').load(PARENT);d={s:data(s,m) for s in ['old','new']};base={s:m.predict(v['x']) for s,v in d.items()}
    statics=['normalized-shrink0.1-C1.0','normalized-shrink0.1-C10.0'];dyns=['split_kinetics-C1.0-g0.25','split_pattern-C1.0-g0.25'];ws=[(.5,.25,.25),(.4,.4,.2),(.4,.3,.3),(.3,.4,.3),(.25,.5,.25),(.25,.25,.5)]
    save(OUT/'metric-ensemble-protocol.json',dict(static_heads=statics,dynamic_heads=dyns,weights=ws,source_only_fit=True,development_selection=True,sealed_test_scored=False));rows=[];arrays={}
    with np.load(OUT/'metric-predictions.npz') as met,np.load(OUT/'margin-predictions.npz') as mar:
        for a in statics:
            for b in dyns:
                for i,w in enumerate(ws):
                    name=f'{a}__{b}__w{i}';p={s:w[0]*base[s]+w[1]*met[a+'__'+s]+w[2]*mar[b+'__'+s] for s in d}
                    rows.append(dict(id=name,static=a,dynamic=b,weights=w,metrics={s:score(d[s]['y'],v) for s,v in p.items()}));arrays.update({name+'__'+s:v for s,v in p.items()})
    save(dest,dict(probes=rows));np.savez_compressed(OUT/'metric-ensemble-predictions.npz',**arrays)
    print(json.dumps([dict(id=r['id'],scores={s:[v['macro_f1'],v['accuracy']] for s,v in r['metrics'].items()}) for r in sorted(rows,key=lambda r:-r['metrics']['new']['accuracy'])[:8]],indent=2))
if __name__=='__main__':run()
