"""Pointwise source-support routing; no target-wide statistics or row IDs."""
from guard_probe import *

def run():
    if (OUT/'route-probes.json').exists():raise FileExistsError('Frozen diagnostic exists')
    m,d,files=load();state=m.meta['gas_experts']['toluene_coef'];c=np.asarray(state['centers']);sk=kernel(c,c,state['gamma']);np.fill_diagonal(sk,0.)
    reference=float(np.quantile(sk.max(1),.95))
    specs=['shape0.4-w2.0-all','shape0.4-w4.0-all','shape0.2-w2.0-all','shape0.2-w4.0-all']
    save(OUT/'route-protocol.json',dict(created_at=datetime.now(timezone.utc).isoformat(),source_support_reference=reference,
        cutoff_factors=[.65,.8,.95],transition_widths=[0.,.1],odds_proposals=specs,
        source_only_fit=True,pointwise_inference=True,old_and_new_are_development=True,sealed_test_scored=False))
    probes=[];predictions={};parent={k:m.predict(v['x']) for k,v in d.items() if k!='source'}
    support={k:gas_experts.features(v['x'],state).max(1) for k,v in d.items() if k!='source'}
    with np.load(OUT/'odds-predictions.npz') as pool:
        for name in specs:
            for factor in [.65,.8,.95]:
                for width in [0.,.1]:
                    pred={};routes={}
                    for k in ['old','new']:
                        alpha=(support[k]<factor*reference).astype(float) if width==0 else np.clip((factor*reference-support[k])/width,0.,1.)
                        pred[k]=(1-alpha[:,None])*parent[k]+alpha[:,None]*pool[name+'__'+k]
                        routes[k]=dict(mean=float(alpha.mean()),changed_predictions=int((pred[k].argmax(1)!=parent[k].argmax(1)).sum()))
                    identity=f'{name}-cut{factor}-width{width}'
                    probes.append(dict(id=identity,proposal=name,factor=factor,width=width,metrics={k:score(d[k]['y'],p) for k,p in pred.items()},routes=routes))
                    predictions.update({identity+'__'+k:p for k,p in pred.items()})
    save(OUT/'route-probes.json',dict(source_support_reference=reference,probes=probes))
    np.savez_compressed(OUT/'route-predictions.npz',**predictions)
    parent_metrics={k:score(d[k]['y'],p) for k,p in parent.items()}
    guarded=[r for r in probes if all(r['metrics']['old'][k]>=parent_metrics['old'][k]-1e-12 for k in ('macro_f1','accuracy'))]
    for title,items in [('TOP',probes),('GUARDED',guarded)]:
        print(title,json.dumps([{'id':r['id'],'metrics':{s:{k:v[k] for k in ('macro_f1','accuracy')} for s,v in r['metrics'].items()},'routes':r['routes']} for r in sorted(items,key=lambda r:-r['metrics']['new']['macro_f1'])[:8]]))

if __name__=='__main__':run()
