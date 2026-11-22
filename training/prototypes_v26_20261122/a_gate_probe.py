"""Confidence/support gates for cross-fitted pair heads; no target fitting."""
from a_data import *
import joblib
from sklearn.neighbors import NearestNeighbors
from a_crossfit_pair import transform


def main():
    folder=OUT/'A-pair-gates';folder.mkdir(exist_ok=True);_,d=arrays();m=app.backend('A').load(ROOT/read(ROOT/'output/compensation_v25_20261122/A-joint-continuation/comparison.json')['selected_checkpoint']);base={s:m.predict(v['x']) for s,v in d.items() if s!='train'};baseline={s:metrics(d[s]['y'],p) for s,p in base.items()};results=[]
    candidates=['stratified3-diagonal-hist-7','stratified3-diagonal-logistic-0.01','leave_batch_out-diagonal-hist-15']
    save(folder/'protocol.json',dict(candidates=candidates,fit='Reuse source-only cross-fitted heads. Gates use current parent confidence and source reference distance, no query labels.',baseline=baseline))
    for name in candidates:
        path=OUT/'A-crossfit-pair'/name;head=joblib.load(path/'model.joblib');prob=np.load(path/'probabilities.npz');z=head['scaler'].transform(transform(d['train']['x'],head['state'],head['kind']));index=NearestNeighbors(n_neighbors=2,algorithm='brute').fit(z);reference=index.kneighbors(z)[0][:,1];cutoffs=np.quantile(reference,[.5,.9,.99]);distance={s:index.kneighbors(head['scaler'].transform(transform(v['x'],head['state'],head['kind'])),n_neighbors=1)[0][:,0] for s,v in d.items() if s!='train'}
        for threshold in [.6,.7,.8,.9,.95,1.01]:
            for width in [0.,.1]:
                for support in [0.,*cutoffs]:
                    for strength in [.5,.75,1.]:
                        scores={}
                        for split,b in base.items():
                            conf=b.max(1);gate=(conf<threshold).astype(float) if not width else np.clip((threshold-conf)/width,0.,1.);gate*=distance[split]>=support;alpha=strength*gate
                            p=b.copy();mask=np.isin(b.argmax(1),[0,3]);ids=np.flatnonzero(mask);mass=b[ids,0]+b[ids,3];target=np.c_[1-prob[split][ids],prob[split][ids]]*mass[:,None];ix=np.ix_(ids,[0,3]);p[ix]=(1-alpha[ids,None])*b[ix]+alpha[ids,None]*target;scores[split]=metrics(d[split]['y'],p)
                        v=scores['validation'];ref=baseline['validation'];passed=v['accuracy']>=ref['accuracy'] and v['macro_f1']>=ref['macro_f1'];results.append(dict(id=name,threshold=threshold,width=width,support=float(support),strength=strength,scores=scores,passed=passed))
    ranked=sorted([r for r in results if r['passed']],key=lambda r:-r['scores']['batch10']['accuracy']);save(folder/'comparison.json',dict(baseline=baseline,results=results,ranked=ranked))
    for r in ranked[:10]:print({k:v for k,v in r.items() if k!='scores'},r['scores']['batch10']['accuracy'],r['scores']['batch10']['acetaldehyde_recall'],flush=True)

if __name__=='__main__':main()
