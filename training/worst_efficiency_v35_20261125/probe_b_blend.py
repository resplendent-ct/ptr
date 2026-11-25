from common import *
from sklearn.ensemble import HistGradientBoostingRegressor,HistGradientBoostingClassifier
m,t,v=dataset('B');x=t['x'];y=t['y'];vx=v['x'];vy=v['y'];base=m.predict(vx);trainbase=m.predict(x)
def metrics(p):
 e=p-vy;short=e[vy<=30];return dict(mae=float(abs(e).mean()),rmse=float(np.sqrt((e*e).mean())),short_mae=float(abs(short).mean()),short_rmse=float(np.sqrt((short*short).mean())))
report=[]
for seed,mag in ((2903,.3),(1701,.2)):
 g,b=transform('B',t,seed,mag,m);old=m.predict(vx*g+b);trainold=m.predict(x*g+b);ref=metrics(old)
 z=np.c_[np.sign(x)*np.log1p(abs(x)),trainold/1000,trainbase/1000,(trainbase-trainold)/1000];vz=np.c_[np.sign(vx)*np.log1p(abs(vx)),old/1000,base/1000,(base-old)/1000]
 for targetkind in ('better','fraction','rul'):
  target=(abs(trainbase-y)<abs(trainold-y)).astype(float) if targetkind=='better' else np.clip((y-trainold)/(trainbase-trainold+1e-8),0,1) if targetkind=='fraction' else y
  for leaves in (7,15,31):
   for weight in (1,10):
    model=HistGradientBoostingRegressor(loss='squared_error',max_iter=180,max_leaf_nodes=leaves,min_samples_leaf=20,l2_regularization=10,learning_rate=.05,early_stopping=False,random_state=42).fit(z,target,sample_weight=np.where(y<=30,weight,1))
    raw=model.predict(vz)
    for cut in ((.25,.5,.75) if targetkind=='better' else (0,)):
     out=np.where(raw>=cut,base,old) if targetkind=='better' else old+np.clip(raw,0,1)*(base-old) if targetkind=='fraction' else np.maximum(raw,0)
     r=metrics(out);r['allowed']=r['short_mae']<=ref['short_mae']*1.03 and r['short_rmse']<=ref['short_rmse']*1.03
     rec=dict(seed=seed,target=targetkind,leaves=leaves,weight=weight,cut=cut,metrics=r);report.append(rec)
     if r['allowed'] or r['short_rmse']<40:print(json.dumps(rec),flush=True)
(OUT/'B-blend-probe.json').write_text(json.dumps(report,indent=2));print('DONE',flush=True)
