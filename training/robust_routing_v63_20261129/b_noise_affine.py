from common import *
import stage_recovery as sr,source_denoising as dn
P=ROOT/'output/supported_adaptation_v62_20261129';run=json.loads((P/'sdk-supported-adaptation-v62-B-linux-final/report.json').read_text());m=app.backend('B').load(ROOT/run['rounds'][-1]['checkpoint']);_,_,b,data=load('B');tr=data['train'];v=data['validation'];ref=sr.reference_without_expert(m,m.meta['input_alignment']);state=dn.state_of(m);results=[]
for suffix in ('linux-development6','linux-final'):
 folder=P/f'sdk-supported-adaptation-v62-B-{suffix}';d=app.rows_data([json.loads(l) for l in (folder/'noise/validation.jsonl').read_text().splitlines()],m);x=d['x'];y=d['y'];p=m.predict(x);raw=ref._predict_native(x);short=y<=30;active=sr.route_indices(m,x)<0
 for slope in (1.,1.025,1.05,1.1,1.2,1.3,1.5,1.75,2.):
  for intercept in (-300.,-200.,-150.,-100.,-75.,-50.,-30.,-20.,-10.,0.):
   for lower in (0.,30.,120.,240.):
    q=np.where(active&(p>lower),np.maximum(lower,slope*p+intercept),p);results.append(dict(suffix=suffix,config=dict(slope=slope,intercept=intercept,lower=lower),parent=metrics(y,p),candidate=metrics(y,q),short_reference=metrics(y[short],raw[short]),short_candidate=metrics(y[short],q[short])))
(OUT/'B-noise-affine.json').write_text(json.dumps(results,indent=2))
for suffix in ('linux-development6','linux-final'):
 good=[r for r in results if r['suffix']==suffix and all(r['short_candidate'][k]<=r['short_reference'][k]+1e-8 for k in ('rmse','mae')) and r['candidate']['rmse']<=r['parent']['rmse']+1e-8];print('FEASIBLE',suffix,len(good),flush=True)
 for r in sorted(good,key=lambda r:r['candidate']['rmse'])[:8]:print(r,flush=True)
