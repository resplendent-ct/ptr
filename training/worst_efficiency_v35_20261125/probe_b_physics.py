from common import *
m,t,v=dataset('B');x=t['x'];vx=v['x'];y=v['y'];A=np.zeros((3,6));A[0,[3,4,0]]=[1,-1,-1];A[1,[3,2,1]]=[1,-1,-1];A[2,[4,2,5]]=[1,-1,-1];P=np.eye(6)-A.T@np.linalg.inv(A@A.T)@A
families=[[o+i for i in (3,5,8,9,11,12)] for o in (0,17)]
def repair(raw,which):
 out=raw.copy()
 for axis in which:
  ids=families[axis];z=np.log(raw[:,ids]);res=np.max(abs(z@A.T),axis=1);mask=res>1e-6
  out[np.ix_(np.flatnonzero(mask),ids)]=np.exp(z[mask]@P)
 return out
for split,a in [('train',x),('validation',vx)]:print('original residual',split,[float(np.max(abs(np.log(a[:,ids])@A.T))) for ids in families],flush=True)
def met(p):
 e=p-y;a=e[y<=30];return dict(mae=float(abs(e).mean()),rmse=float(np.sqrt((e*e).mean())),short_mae=float(abs(a).mean()),short_rmse=float(np.sqrt((a*a).mean())))
report=[]
for seed,mag in ((1701,.2),(2903,.3)):
 g,b=transform('B',t,seed,mag,m);raw=vx*g+b;old=m.predict(raw);ref=met(old)
 for axes in ([0],[1],[0,1]):
  repaired=repair(raw,axes);full=m.predict(repaired)
  for low,high,alpha in [(None,None,None),(120,500,.05),(240,500,.03),(120,240,0)]:
   q=full if low is None else np.where((old<=low)&(full<=high),old+alpha*(full-old),full);r=met(q);r['allowed']=r['mae']<ref['mae'] and r['rmse']<=ref['rmse'] and r['short_mae']<=ref['short_mae']*1.03 and r['short_rmse']<=ref['short_rmse']*1.03
   result=dict(seed=seed,axes=axes,low=low,high=high,fraction=alpha,metrics=r);report.append(result);print(result,flush=True)
(OUT/'B-physics-probe.json').write_text(json.dumps(report,indent=2))
