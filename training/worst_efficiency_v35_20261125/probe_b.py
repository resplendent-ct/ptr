from common import *
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
m,t,v=dataset('B');x=t['x'];y=t['y'];vx=v['x'];vy=v['y'];base=m.predict(vx)
old={}
for seed,mag in ((1701,.2),(2903,.3)):
 g,b=transform('B',t,seed,mag,m);old[seed]=m.predict(vx*g+b)
z=np.sign(x)*np.log1p(abs(x));vz=np.sign(vx)*np.log1p(abs(vx));sc=StandardScaler().fit(z);z=sc.transform(z);vz=sc.transform(vz)
def score(p):
 e=p-vy;short=e[vy<=30];return dict(mae=float(abs(e).mean()),rmse=float(np.sqrt((e*e).mean())),short_mae=float(abs(short).mean()),short_rmse=float(np.sqrt((short*short).mean())))
refs={seed:score(p) for seed,p in old.items()};report=[]
for threshold in (30,60,160):
 for leaves in (7,15):
  model=HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=leaves,min_samples_leaf=30,l2_regularization=10,learning_rate=.06,early_stopping=False,random_state=42).fit(z,y<=threshold)
  prob=model.predict_proba(vz)[:,1]
  for cutoff in (.01,.05,.1,.25,.5):
   rows={}
   for seed,p in old.items():
    out=np.where(prob>=cutoff,np.minimum(p,base),base);r=score(out);ref=refs[seed];r['allowed']=r['short_mae']<=ref['short_mae']*1.03 and r['short_rmse']<=ref['short_rmse']*1.03;r['recovered']=r['mae']<=109.77095864*1.03;rows[seed]=r
   result=dict(threshold=threshold,leaves=leaves,cutoff=cutoff,results=rows);report.append(result)
   if rows[2903]['allowed']:print(json.dumps(result),flush=True)
(OUT/'B-gate-probe.json').write_text(json.dumps(dict(refs=refs,candidates=report),indent=2));print('BEST',sorted(report,key=lambda r:r['results'][2903]['mae'])[:2],flush=True)
