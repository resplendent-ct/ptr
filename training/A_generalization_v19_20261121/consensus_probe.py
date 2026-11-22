"""Source-only auxiliary-head consensus to temper high-confidence odds changes."""
from guard_probe import *
def run():
    dest=OUT/'consensus-probes.json'
    if dest.exists():raise FileExistsError(dest)
    m,d,_=load();save(OUT/'consensus-protocol.json',dict(heads=['shape-g0.5-a0.1','kinetics-g0.5-a1.0'],weights=[.1,.25,.5],routes=['shape0.2-w4.0-all-cut0.8-width0.0','shape0.4-w4.0-all-cut0.8-width0.0'],source_only_fit=True,development_selection=True,sealed_test_scored=False))
    rows=[]
    with np.load(OUT/'route-predictions.npz') as routes,np.load(OUT/'diagnostic-predictions.npz') as heads:
        for r in read(OUT/'consensus-protocol.json')['routes']:
            for h in read(OUT/'consensus-protocol.json')['heads']:
                for w in [.1,.25,.5]:
                    ps={s:(1-w)*routes[r+'__'+s]+w*heads[h+'__'+s] for s in ['old','new']}
                    rows.append(dict(route=r,head=h,weight=w,metrics={s:score(d[s]['y'],p) for s,p in ps.items()}))
    save(dest,dict(probes=rows));print(json.dumps([dict(route=r['route'],head=r['head'],weight=r['weight'],scores={s:[v['macro_f1'],v['accuracy']] for s,v in r['metrics'].items()}) for r in rows],indent=2))
if __name__=='__main__':run()
