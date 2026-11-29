from common import *
import stage_recovery as sr
P=ROOT/'output/supported_adaptation_v62_20261129';results=[]
for suffix,anchor in [('linux-development6','linux-development'),('linux-final','linux-final')]:
 folder=P/f'sdk-supported-adaptation-v62-B-{suffix}';rows=json.loads((folder/'report.json').read_text())['rounds'];vfolder=P/f'sdk-bc-rmse-v58-B-{anchor}';references=json.loads((vfolder/'report.json').read_text())['rounds']
 for r,v58 in zip(rows,references):
  m=app.backend('B').load(ROOT/r['checkpoint']);d=app.rows_data([json.loads(l) for l in (folder/r['stage']/'validation.jsonl').read_text().splitlines()],m);x=d['x'];y=d['y'];short=y<=30;p=m.predict(x);route=sr.route_indices(m,x)
  for amount in (.99,.97,.95,.9,.8):
   q=np.where((route>=0)&(p>30)&(p<=240),30+amount*(p-30),p);results.append(dict(suffix=suffix,round=r['round'],factor=amount,parent=metrics(y,p),candidate=metrics(y,q),short_parent=metrics(y[short],p[short]),short_candidate=metrics(y[short],q[short]),short_v58=v58['shortlife']))
(OUT/'B-post-guard-contraction.json').write_text(json.dumps(results,indent=2))
for suffix in ('linux-development6','linux-final'):
 for a in (.99,.97,.95,.9,.8):
  rs=[r for r in results if r['factor']==a and r['suffix']==suffix];print(suffix,a,'global_delta',np.mean([r['candidate']['rmse']-r['parent']['rmse'] for r in rs]),'short_max',{k:max(r['short_candidate'][k]/r['short_v58'][k]-1 for r in rs) for k in ('rmse','mae')},flush=True)
