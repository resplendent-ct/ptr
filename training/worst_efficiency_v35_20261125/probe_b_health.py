from common import *
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
m,t,v=dataset('B');x=t['x'];vx=v['x'];y=t['y'];vy=v['y'];p=m.predict(vx);g,b=transform('B',t,2903,.3,m);old=m.predict(vx*g+b)
groups=t['groups'];fraction=np.zeros(len(y));weight=np.zeros(len(y))
for group in np.unique(groups):
 ids=groups==group;fraction[ids]=y[ids]/max(1,y[ids].max());weight[ids]=len(y)/len(np.unique(groups))/ids.sum()
def met(q):
 e=q-vy;a=e[vy<=30];return dict(mae=float(abs(e).mean()),rmse=float(np.sqrt((e*e).mean())),short_mae=float(abs(a).mean()),short_rmse=float(np.sqrt((a*a).mean())))
ref=met(old);report=[]
for features in ('all','spectral'):
 indices=np.arange(34) if features=='all' else np.array([0,1,2,4,14,15,16,17,18,19,21,31,32,33]);a=x[:,indices];z=np.sign(a)*np.log1p(abs(a));a=vx[:,indices];vz=np.sign(a)*np.log1p(abs(a));sc=StandardScaler().fit(z);z=sc.transform(z);vz=sc.transform(vz)
 for targetcut in (.1,.2,.3):
  for kind in ('linear','tree'):
   if kind=='linear':model=LogisticRegression(C=.1,class_weight='balanced',max_iter=2000).fit(z,fraction<=targetcut,sample_weight=weight)
   else:model=HistGradientBoostingClassifier(max_iter=160,max_leaf_nodes=15,min_samples_leaf=20,l2_regularization=10,class_weight='balanced',early_stopping=False,random_state=42).fit(z,fraction<=targetcut,sample_weight=weight)
   prob=model.predict_proba(vz)[:,1]
   for cut in (.001,.01,.05,.1,.25,.5,.75):
    for low in (120,240,500):
     keep=(prob>=cut)&(old<=low);q=np.where(keep,old,p);r=met(q);r['allowed']=r['short_mae']<=ref['short_mae']*1.03 and r['short_rmse']<=ref['short_rmse']*1.03
     rec=dict(features=features,targetcut=targetcut,kind=kind,cut=cut,low=low,metrics=r);report.append(rec)
allowed=sorted([r for r in report if r['metrics']['allowed']],key=lambda r:r['metrics']['mae']);print('BEST ALLOWED',allowed[:8],flush=True)
print('BEST TAIL',sorted(report,key=lambda r:r['metrics']['short_rmse'])[:3],flush=True)
(OUT/'B-health-probe.json').write_text(json.dumps(report,indent=2))
