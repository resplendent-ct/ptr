from common import *
import stage_recovery as sr
from sklearn.isotonic import IsotonicRegression
P=ROOT/'output/supported_adaptation_v62_20261129';results=[]
for suffix,anchor in [('linux-development6','linux-development'),('linux-final','linux-final')]:
 folder=P/f'sdk-supported-adaptation-v62-B-{suffix}';rows=json.loads((folder/'report.json').read_text())['rounds'];references=json.loads((P/f'sdk-bc-rmse-v58-B-{anchor}'/'report.json').read_text())['rounds'];cache={}
 for r,v58 in zip(rows,references):
  m=app.backend('B').load(ROOT/r['checkpoint']);d={s:app.rows_data([json.loads(l) for l in (folder/r['stage']/f'{s}.jsonl').read_text().splitlines()],m) for s in ('train','validation')};x=d['validation']['x'];y=d['validation']['y'];short=y<=30;p=m.predict(x);routes=sr.route_indices(m,x);tx=d['train']['x'];ty=d['train']['y'];tp=m.predict(tx);troute=sr.route_indices(m,tx);targets={}
  for method in ('affine','quadratic','isotonic'):
   target=p.copy()
   for route in np.unique(routes[routes>=0]):
    select=(troute==route)&(tp>240);active=(routes==route)&(p>240)
    if select.sum()<100 or not active.any():continue
    a=(tp[select]-240)/1000;av=(p[active]-240)/1000
    if method=='isotonic':
     fit=IsotonicRegression(out_of_bounds='clip').fit(tp[select],ty[select]);target[active]=np.maximum(240.,fit.predict(p[active]))
    else:
     A=np.c_[np.ones(len(a)),a] if method=='affine' else np.c_[np.ones(len(a)),a,a*a];B=np.c_[np.ones(len(av)),av] if method=='affine' else np.c_[np.ones(len(av)),av,av*av];w=np.linalg.solve(A.T@A+100*np.eye(A.shape[1]),A.T@(ty[select]-tp[select]));target[active]=np.maximum(240,p[active]+B@w)
   targets[method]=target
  for method,target in targets.items():
   for amount in (.1,.25,.5,1.):
    q=p+amount*(target-p);q=np.where((routes>=0)&(p>30)&(p<=240),30+.97*(p-30),q);results.append(dict(suffix=suffix,round=r['round'],stage=r['stage'],config=dict(method=method,amount=amount),parent=metrics(y,p),candidate=metrics(y,q),short_parent=metrics(y[short],p[short]),short_candidate=metrics(y[short],q[short]),short_v58=v58['shortlife']))
 print('DONE',suffix,flush=True)
(OUT/'B-calibrated-curve.json').write_text(json.dumps(results,indent=2))
for suffix in ('linux-development6','linux-final'):
 for method in ('affine','quadratic','isotonic'):
  for amount in (.1,.25,.5,1.):
   rs=[r for r in results if r['suffix']==suffix and r['config']==dict(method=method,amount=amount)];print(suffix,method,amount,'delta',np.mean([r['candidate']['rmse']-r['parent']['rmse'] for r in rs if r['round']%2==0]),'short_max',{k:max(r['short_candidate'][k]/r['short_v58'][k]-1 for r in rs) for k in ('rmse','mae')},flush=True)
