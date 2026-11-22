"""Conditional-noise whitening with anonymous source lifetime prototypes."""
from health_prototypes import *
from sklearn.preprocessing import StandardScaler


def main():
    folder=OUT/'B-inverse';folder.mkdir(exist_ok=True);cp=ROOT/read(OUT/'B-spectral-continuation/comparison.json')['selected_checkpoint'];m=app.backend('B').load(cp);tr,_,_=dataset('B','train',m);va,_,_=dataset('B','validation',m)
    pt=m.predict(tr['x']);pv=m.predict(va['x']);base=score('B',va['y'],pv);old=app.policy.regression_ranges(pv,va['y']);results=[]
    save(folder/'protocol.json',dict(baseline=base,fit='Source-only numerical covariance within lifetime bins. No device membership. Source joint-feature/lifetime prototypes. Query predictions use only current numeric inputs.',views=['log','log1p','physical'],dimensions=[2,4,8,16],bins=[30,120]))
    for view in ['log','log1p','physical']:
      def value(x):
        if view=='physical':return m.normalized(x)
        return np.sign(x)*(np.log(np.maximum(abs(x),1e-12)) if view=='log' else np.log1p(abs(x)))
      sc=StandardScaler().fit(value(tr['x']));zt=np.clip(sc.transform(value(tr['x'])),-20,20);zv=np.clip(sc.transform(value(va['x'])),-20,20)
      for width in [30,120]:
        labels=np.floor(tr['y']/width).astype(int);count=np.bincount(labels);means=np.zeros((len(count),zt.shape[1]));np.add.at(means,labels,zt);means/=np.maximum(count,1)[:,None];noise=zt-means[labels];e,u=np.linalg.eigh(noise.T@noise/len(noise));floor=max(np.median(e)*.1,1e-4);whitener=(u/np.sqrt(np.maximum(e,floor)))@u.T;pca=PCA(n_components=16).fit(zt@whitener)
        for dim in [2,4,8,16]:
          name=f'{view}-{width}-{dim}';dest=folder/name;dest.mkdir(exist_ok=True)
          if (dest/'result.json').exists():results.append(read(dest/'result.json'));continue
          matrix=whitener@pca.components_[:dim].T;x=zt@matrix;q=zv@matrix;km=MiniBatchKMeans(n_clusters=512,n_init=3,batch_size=2048,max_iter=100,random_state=42).fit(np.c_[x,tr['y']/120]);c=km.labels_;mass=np.bincount(c,minlength=512);use=mass>0;centers=np.zeros((512,dim));target=np.zeros((512,2));np.add.at(centers,c,x);np.add.at(target,c,np.c_[tr['y'],tr['y']-pt]);centers=centers[use]/mass[use,None];target=target[use]/mass[use,None];mass=mass[use]
          nn=NearestNeighbors(n_neighbors=min(128,len(centers)),n_jobs=1,algorithm='brute').fit(centers);distance,index=nn.kneighbors(q);scores=[];heads={}
          for temp in [.25,1.,4.,16.,64.]:
            for prior in [0.,1.]:
              logw=-.5*(distance**2-distance[:,:1]**2)/temp+prior*np.log(mass[index]);logw-=logw.max(1,keepdims=True);weight=np.exp(logw);weight/=weight.sum(1,keepdims=True);head=(weight[:,:,None]*target[index]).sum(1)
              for mode,delta in [('direct',head[:,0]-pv),('residual',head[:,1])]:
                heads[f'{temp}-{prior}-{mode}']=delta
                for cap in [60.,240.,0.]:
                  change=cap*np.tanh(delta/cap) if cap else delta
                  for strength in [.1,.25,.5,1.]:
                    p=np.maximum(0,pv+strength*change);metrics=score('B',va['y'],p);ranges=app.policy.regression_ranges(p,va['y']);passed=app.improves('B',metrics,base) and ranges[0]['mae']<=old[0]['mae']*1.03 and ranges[0]['rmse']<=old[0]['rmse']*1.03;scores.append(dict(temp=temp,prior=prior,mode=mode,cap=cap,strength=strength,metrics=metrics,passed=passed))
          good=[r for r in scores if r['passed']];selected=min(good,key=lambda r:r['metrics']['mae']) if good else None;row=dict(id=name,scores=scores,selected=selected);save(dest/'result.json',row);np.savez_compressed(dest/'model.npz',mean=sc.mean_,scale=sc.scale_,matrix=matrix,centers=centers,target=target,mass=mass);np.savez_compressed(dest/'predictions.npz',parent=pv,**heads);results.append(row);print(name,selected,flush=True)
    save(folder/'comparison.json',dict(baseline=base,results=results))


if __name__=='__main__':main()
