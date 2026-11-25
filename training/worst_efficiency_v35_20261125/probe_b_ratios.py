from common import *
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
m,t,v=dataset('B');x=t['x'];vx=v['x'];y=t['y'];vy=v['y'];p=m.predict(vx);g,b=transform('B',t,2903,.3,m);old=m.predict(vx*g+b)
def features(a):
 log=np.log(np.maximum(abs(a),1e-9));ratio=log[:,:17]-log[:,17:];shapes=[]
 for o in (0,17):
  shapes.extend([log[:,o:o+3]-np.log(np.maximum(abs(a[:,o:o+3]).sum(1,keepdims=True),1e-9)),log[:,[o+4,o+14]]-log[:,o+16:o+17],a[:,[o+3,o+5,o+6,o+7,o+12,o+13,o+15]]])
 return np.c_[ratio,*shapes]
z=features(x);vz=features(vx);sc=StandardScaler().fit(z);z=sc.transform(z);vz=sc.transform(vz)
groups=t['groups'];fraction=np.zeros(len(y));weight=np.zeros(len(y))
for group in np.unique(groups):
 ids=groups==group;fraction[ids]=y[ids]/max(1,y[ids].max());weight[ids]=len(y)/len(np.unique(groups))/ids.sum()
def met(q):
 e=q-vy;a=e[vy<=30];return dict(mae=float(abs(e).mean()),rmse=float(np.sqrt((e*e).mean())),short_mae=float(abs(a).mean()),short_rmse=float(np.sqrt((a*a).mean())))
ref=met(old);report=[]
for target in ('absolute30','absolute60','relative10','relative20'):
 yy= y<=30 if target=='absolute30' else y<=60 if target=='absolute60' else fraction<=.1 if target=='relative10' else fraction<=.2
 for kind in ('linear','qda','tree'):
  if kind=='linear':model=LogisticRegression(C=.1,class_weight='balanced',max_iter=2000).fit(z,yy,sample_weight=weight)
  elif kind=='qda':model=QuadraticDiscriminantAnalysis(reg_param=.1,priors=[.5,.5]).fit(z,yy)
  else:model=HistGradientBoostingClassifier(max_iter=160,max_leaf_nodes=15,min_samples_leaf=30,l2_regularization=10,class_weight='balanced',early_stopping=False,random_state=42).fit(z,yy,sample_weight=weight)
  prob=model.predict_proba(vz)[:,1]
  for cut in (.001,.01,.05,.1,.25,.5,.75):
   for low in (120,240):
    keep=(prob>=cut)&(old<=low);q=np.where(keep,old,p);r=met(q);r['allowed']=r['short_mae']<=ref['short_mae']*1.03 and r['short_rmse']<=ref['short_rmse']*1.03
    rec=dict(target=target,kind=kind,cut=cut,low=low,metrics=r);report.append(rec)
allowed=sorted([r for r in report if r['metrics']['allowed']],key=lambda r:r['metrics']['mae']);print('BEST ALLOWED',allowed[:5],flush=True)
(OUT/'B-ratio-probe.json').write_text(json.dumps(report,indent=2))
