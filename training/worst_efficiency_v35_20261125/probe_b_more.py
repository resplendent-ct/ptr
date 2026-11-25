from common import *
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier
m,t,v=dataset('B');x=t['x'];y=t['y'];vx=v['x'];vy=v['y'];base=m.predict(vx);old={}
for seed,mag in ((1701,.2),(2903,.3)):
 g,b=transform('B',t,seed,mag,m);old[seed]=m.predict(vx*g+b)
def score(p):
 e=p-vy;short=e[vy<=30];return dict(mae=float(abs(e).mean()),rmse=float(np.sqrt((e*e).mean())),short_mae=float(abs(short).mean()),short_rmse=float(np.sqrt((short*short).mean())))
refs={seed:score(p) for seed,p in old.items()};report=[]
def evaluate(prob,desc):
 for cut in (.001,.01,.05,.1,.25,.5,.8):
  rows={}
  for seed,p in old.items():
   out=np.where(prob>=cut,np.minimum(p,base),base);r=score(out);ref=refs[seed];r['allowed']=r['short_mae']<=ref['short_mae']*1.03 and r['short_rmse']<=ref['short_rmse']*1.03;r['recovered']=r['mae']<=109.77095864*1.03;rows[seed]=r
  rec=dict(**desc,cutoff=cut,results=rows);report.append(rec)
  if rows[2903]['allowed']:print(json.dumps(rec),flush=True)
for features in ('all','spectral'):
 indices=np.arange(34) if features=='all' else np.array([0,1,2,4,14,15,16,17,18,19,21,31,32,33]);a=x[:,indices];b=vx[:,indices]
 z=np.sign(a)*np.log1p(abs(a)) if features=='all' else np.log(np.maximum(abs(a),1e-10));vz=np.sign(b)*np.log1p(abs(b)) if features=='all' else np.log(np.maximum(abs(b),1e-10));sc=StandardScaler().fit(z);z=sc.transform(z);vz=sc.transform(vz)
 for threshold in (30,60,160):
  for c in (.01,.1,1):
   model=LogisticRegression(C=c,class_weight='balanced',max_iter=2000).fit(z,y<=threshold);evaluate(model.predict_proba(vz)[:,1],dict(family='logistic',features=features,threshold=threshold,regularizer=c))
  for reg in (.1,1.):
   model=QuadraticDiscriminantAnalysis(reg_param=reg,priors=[.5,.5]).fit(z,y<=threshold);evaluate(model.predict_proba(vz)[:,1],dict(family='qda',features=features,threshold=threshold,regularizer=reg))
  model=HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=15,min_samples_leaf=30,l2_regularization=10,learning_rate=.06,class_weight='balanced',early_stopping=False,random_state=42).fit(z,y<=threshold)
  evaluate(model.predict_proba(vz)[:,1],dict(family='tree_balanced',features=features,threshold=threshold))
(OUT/'B-gate-more.json').write_text(json.dumps(dict(refs=refs,candidates=report),indent=2))
allowed=[r for r in report if r['results'][2903]['allowed']];print('BEST ALLOWED',sorted(allowed,key=lambda r:r['results'][2903]['mae'])[:5],flush=True)
# Diagnostics only: do not fit or make inference decisions with these targets.
for s,p in old.items():print('PARENT',s,'short',np.quantile(p[vy<=30],[0,.25,.5,.75,.9,1]),'fraction low',[(k,float((p<k).mean())) for k in (30,60,100,200)],flush=True)
