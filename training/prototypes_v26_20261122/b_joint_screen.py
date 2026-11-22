"""Combine the two source-only physical and support corrections."""
from health_prototypes import *
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors


def main():
    folder=OUT/'B-joint-screen';folder.mkdir(exist_ok=True);cp=ROOT/read(OUT/'B-spectral-continuation/comparison.json')['selected_checkpoint'];m=app.backend('B').load(cp)
    tr,_,_=dataset('B','train',m);va,_,_=dataset('B','validation',m);pv=m.predict(va['x']);base=score('B',va['y'],pv);old=app.policy.regression_ranges(pv,va['y']);heads=[]
    for name,field in [('energy-240-spline5','1000.0-raw'),('bands-500-poly2','10.0-raw'),('frequency-240-spline5','100.0-raw')]:
        heads.append(np.load(OUT/'B-additive'/name/'predictions.npz')[field])
    sc=StandardScaler().fit(tr['x'][:,[4,21,14,31,15,32]]);x=np.clip(sc.transform(tr['x'][:,[4,21,14,31,15,32]]),-20,20);q=np.clip(sc.transform(va['x'][:,[4,21,14,31,15,32]]),-20,20);rng=np.random.default_rng(42);ix=rng.choice(len(x),min(6000,len(x)),replace=False);est=NearestNeighbors(n_neighbors=2,n_jobs=1).fit(x[ix]);dt=est.kneighbors(x)[0];own=np.zeros(len(x),dtype=bool);own[ix]=True;dt=np.where(own,dt[:,1],dt[:,0]);dv=est.kneighbors(q,n_neighbors=1)[0][:,0];records=[]
    for quantile in [.99,.999]:
      threshold=float(np.quantile(dt,quantile));prior=float(np.quantile(tr['y'][dt>=threshold],.25));support=np.clip((dv-threshold)/max(threshold,.001),0,1)
      for mode,direct in [('energy',heads[0]),('bands',heads[1]),('frequency',heads[2]),('mean',np.mean(heads,axis=0)),('median',np.median(heads,axis=0))]:
        delta=direct-pv;gate=np.clip((pv-np.where(delta<0,0.,750.))/240.,0,1)
        for a in [.125,.25,.375,.5]:
          physical=np.maximum(0,pv+a*gate*delta)
          for b in [0,.25,.5,.75,1.]:
            pred=np.maximum(0,physical+b*support*np.minimum(0,prior-physical));metrics=score('B',va['y'],pred);ranges=app.policy.regression_ranges(pred,va['y']);passed=app.improves('B',metrics,base) and ranges[0]['mae']<=old[0]['mae']*1.03 and ranges[0]['rmse']<=old[0]['rmse']*1.03
            records.append(dict(quantile=quantile,threshold=threshold,prior=prior,mode=mode,physical_strength=a,support_strength=b,metrics=metrics,passed=passed))
    good=sorted([r for r in records if r['passed']],key=lambda r:r['metrics']['mae']);save(folder/'comparison.json',dict(baseline=base,records=records,selected=good[0] if good else None));np.savez_compressed(folder/'support.npz',centers=x[ix],mean=sc.mean_,scale=sc.scale_,distance=dv,source_distance=dt);print(good[:10],flush=True)


if __name__=='__main__':main()
