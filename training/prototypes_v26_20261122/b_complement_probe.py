"""Combine source spectral extrapolation and compact kernel correction."""
from health_prototypes import *


def main():
    folder=OUT/'B-complements';folder.mkdir(exist_ok=True);m=app.backend('B').load(parent('B'));va,_,_=dataset('B','validation',m);pv=m.predict(va['x']);base=score('B',va['y'],pv);old=app.policy.regression_ranges(pv,va['y']);kernel=np.load(OUT/'B-kernel/all-10.0-1.0/predictions.npz')['heads'][:,0];results=[]
    save(folder/'protocol.json',dict(fit='Reuse source-only fitted models. Sign-specific correction gates use current model-predicted life.',baseline=base,guard='Both pooled errors improve; both short-life errors within3%.'))
    for name in ['energy-240.0-huber','energy-240.0-ridge','energy-500.0-ridge']:
        direct=np.load(OUT/'B-longlife'/name/'predictions.npz')['direct']
        for negative_floor in [0.,240.,500.]:
            for positive_floor in [240.,500.,750.]:
                delta=direct-pv;gate=np.clip((pv-np.where(delta<0,negative_floor,positive_floor))/240.,0,1)
                for cap in [120.,240.,0.]:
                    change=gate*(cap*np.tanh(delta/cap) if cap else delta)
                    for strength in [.25,.5,.75,1.]:
                        for k in [0.,.25,.5,1.]:
                            p=np.maximum(0,pv+strength*change+k*60*np.tanh((kernel-pv)/60));s=score('B',va['y'],p);r=app.policy.regression_ranges(p,va['y']);passed=app.improves('B',s,base) and r[0]['mae']<=old[0]['mae']*1.03 and r[0]['rmse']<=old[0]['rmse']*1.03;results.append(dict(id=name,negative_floor=negative_floor,positive_floor=positive_floor,cap=cap,strength=strength,kernel_strength=k,metrics=s,short_life=r[0],passed=passed))
    ranked=sorted([r for r in results if r['passed']],key=lambda r:r['metrics']['mae']);save(folder/'comparison.json',dict(baseline=base,results=results,ranked=ranked));print(ranked[:8],flush=True)


if __name__=='__main__':main()
