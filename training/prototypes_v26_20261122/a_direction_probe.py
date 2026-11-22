"""Conservative bidirectional pair transfers from source cross-fitting."""
from a_data import *
from gas_conditional_drift import transfer


def main():
    folder=OUT/('A-directions-'+sys.argv[1] if len(sys.argv)>1 else 'A-directions');folder.mkdir(exist_ok=True);_,d=arrays();m=app.backend('A').load(ROOT/read(ROOT/'output/compensation_v25_20261122/A-joint-continuation/comparison.json')['selected_checkpoint'])
    base={s:m.predict(v['x']) for s,v in d.items() if s!='train'};baseline={s:metrics(d[s]['y'],p) for s,p in base.items()};names=['stratified3-diagonal-hist-7','leave_batch_out-diagonal-hist-15','stratified3-sensor-hist-7','stratified3-diagonal-logistic-0.01'];results=[]
    if len(sys.argv)>1:names=[p.parent.name for p in (OUT/'A-crossfit-pair').glob('*/probabilities.npz') if p.parent.name.startswith(('domain','pc') if sys.argv[1]=='domain' else ('cluster',))]
    save(folder/'protocol.json',dict(names=names,fit='No new fits. Source cross-fitted pair evidence only, with probability transfers preserving other class probabilities.',thresholds=[.5,.7,.9,.97,.99,.999],strengths=[.6,.8,1.],guard='Original cumulative accuracy/F1 nonregression. Batch10 is reused development.'))
    for name in names:
        q=np.load(OUT/'A-crossfit-pair'/name/'probabilities.npz')
        for up in [.5,.7,.9,.97,.99,.999,1.01]:
            for down in [.5,.3,.1,.03,.01,.001,-.01]:
                for strength in [.6,.8,1.]:
                    scores={}
                    for split,b in base.items():
                        p=b.copy();top=b.argmax(1);a=(top==0)&(q[split]>up);z=(top==3)&(q[split]<down)
                        mass=strength*b[a,0];p[a,0]-=mass;p[a,3]+=mass;mass=strength*b[z,3];p[z,3]-=mass;p[z,0]+=mass
                        scores[split]=metrics(d[split]['y'],p)
                    v=scores['validation'];r=baseline['validation'];passed=v['accuracy']>=r['accuracy'] and v['macro_f1']>=r['macro_f1'];results.append(dict(id=name,up=up,down=down,strength=strength,scores=scores,passed=passed))
    ranked=sorted([r for r in results if r['passed']],key=lambda r:-r['scores']['batch10']['accuracy']);save(folder/'comparison.json',dict(baseline=baseline,results=results,ranked=ranked))
    for r in ranked[:10]:print({k:v for k,v in r.items() if k!='scores'},r['scores']['batch10']['accuracy'],flush=True)


if __name__=='__main__':main()
