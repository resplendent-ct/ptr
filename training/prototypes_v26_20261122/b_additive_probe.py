"""Source-only low-complexity physical regressions for unseen trajectories."""
from health_prototypes import *
from sklearn.preprocessing import StandardScaler, SplineTransformer, PolynomialFeatures
from sklearn.linear_model import Ridge


def main():
    folder=OUT/'B-additive';folder.mkdir(exist_ok=True)
    cp=ROOT/read(OUT/'B-spectral-continuation/comparison.json')['selected_checkpoint'];m=app.backend('B').load(cp)
    tr,_,_=dataset('B','train',m);va,_,_=dataset('B','validation',m);pv=m.predict(va['x']);base=score('B',va['y'],pv);old=app.policy.regression_ranges(pv,va['y'])
    views={'energy':[2,19],'bands':[0,1,2,17,18,19],'rms':[2,19,11,28],'frequency':[2,19,14,31],'peaks':[2,19,9,26]}
    save(folder/'protocol.json',dict(fit='All coefficients, splines and scaling fit training inputs/labels only. Development used only for candidate comparison.',baseline=base,views=views,transform=['spline3','spline5','poly2','inverse.5','inverse1'],cutoffs=[0,240,500],targets=['raw','sqrt','log']))
    results=[]
    for view,ix in views.items():
      for cutoff in [0,240,500]:
        mask=tr['y']>=cutoff;xt=np.log(np.maximum(abs(tr['x'][:,ix]),1e-12));xv=np.log(np.maximum(abs(va['x'][:,ix]),1e-12));sc=StandardScaler().fit(xt[mask]);zt=sc.transform(xt);zv=sc.transform(xv)
        for kind in ['spline3','spline5','poly2','inverse.5','inverse1']:
          name=f'{view}-{cutoff}-{kind}';dest=folder/name;dest.mkdir(exist_ok=True)
          if (dest/'result.json').exists():results.append(read(dest/'result.json'));continue
          if kind.startswith('spline'):
            transform=SplineTransformer(n_knots=int(kind[-1]),degree=2,extrapolation='linear',include_bias=False);x=transform.fit_transform(zt[mask]);q=transform.transform(zv)
          elif kind=='poly2':
            transform=PolynomialFeatures(2,include_bias=False);x=transform.fit_transform(zt[mask]);q=transform.transform(zv)
          else:
            transform=None;power=float(kind[7:]);x=np.exp(np.clip(-zt[mask]*power,-5,5));q=np.exp(np.clip(-zv*power,-5,5))
          norm=StandardScaler().fit(x);x=norm.transform(x);q=norm.transform(q);y=tr['y'][mask];yt=np.c_[y,np.sqrt(y),np.log1p(y)];mean=yt.mean(0);std=yt.std(0);scores=[];heads={};estimators={}
          for alpha in [10.,100.,1000.]:
            est=Ridge(alpha=alpha).fit(x,(yt-mean)/std);pred=est.predict(q)*std+mean;pred[:,1]=np.maximum(0,pred[:,1])**2;pred[:,2]=np.expm1(np.clip(pred[:,2],0,np.log1p(y.max()*2)));estimators[alpha]=est
            for k,target in enumerate(['raw','sqrt','log']):
              direct=pred[:,k];heads[f'{alpha}-{target}']=direct;delta=direct-pv;gate=np.clip((pv-np.where(delta<0,0.,750.))/240.,0,1)
              for cap in [60.,240.,0.]:
                correction=gate*(cap*np.tanh(delta/cap) if cap else delta)
                for strength in [.25,.5,1.]:
                  p=np.maximum(0,pv+strength*correction);metrics=score('B',va['y'],p);ranges=app.policy.regression_ranges(p,va['y']);passed=app.improves('B',metrics,base) and ranges[0]['mae']<=old[0]['mae']*1.03 and ranges[0]['rmse']<=old[0]['rmse']*1.03
                  scores.append(dict(alpha=alpha,target=target,cap=cap,strength=strength,metrics=metrics,passed=passed))
          good=[r for r in scores if r['passed']];selected=min(good,key=lambda r:r['metrics']['mae']) if good else None;row=dict(id=name,indices=ix,cutoff=cutoff,kind=kind,selected=selected,scores=scores)
          save(dest/'result.json',row);np.savez_compressed(dest/'predictions.npz',parent=pv,**heads);joblib.dump(dict(scaler=sc,transform=transform,norm=norm,estimators=estimators,mean=mean,std=std),dest/'model.joblib');results.append(row);print(name,selected,flush=True)
    save(folder/'comparison.json',dict(baseline=base,results=results))


if __name__=='__main__':main()
