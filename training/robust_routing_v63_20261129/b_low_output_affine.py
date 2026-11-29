from common import *
import stage_recovery as sr
P=ROOT/'output/supported_adaptation_v62_20261129';cases=[]
for root,suffix,anchor in [(P,'linux-development6','linux-development'),(P,'linux-final','linux-final'),(OUT,'linux-development','linux-development')]:
 folder=root/f'sdk-supported-adaptation-v62-B-{suffix}';rows=json.loads((folder/'report.json').read_text())['rounds'];refs=json.loads((root/f'sdk-bc-rmse-v58-B-{anchor}'/'report.json').read_text())['rounds']
 for r,v58 in zip(rows,refs):
  m=app.backend('B').load(ROOT/r['checkpoint']);d=app.rows_data([json.loads(l) for l in (folder/r['stage']/'validation.jsonl').read_text().splitlines()],m);x=d['x'];y=d['y'];p=m.predict(x);active=sr.route_indices(m,x)>=0;cases.append((root.name+'-'+suffix,r['round'],y,p,active,v58['shortlife']))
results=[]
for slope in (.75,.8,.85,.9,.925,.95,.975,1.,1.025,1.05):
 for offset in (-10.,-5.,-2.,-1.,0.,.5,1.,2.,3.,5.,10.):
  for high in (30.,60.,120.,240.):
   rows=[]
   for suffix,round,y,p,active,v58 in cases:
    short=y<=30;q=np.where(active&(p<=high),np.clip(slope*p+offset,0.,high),p);rows.append(dict(suffix=suffix,round=round,parent=metrics(y,p),candidate=metrics(y,q),short_candidate=metrics(y[short],q[short]),short_v58=v58))
   summaries={s:dict(delta=np.mean([r['candidate']['rmse']-r['parent']['rmse'] for r in rows if r['suffix']==s and r['round']%2==0]),short_max={k:max(r['short_candidate'][k]/r['short_v58'][k]-1 for r in rows if r['suffix']==s) for k in ('rmse','mae')}) for s in sorted(set(r['suffix'] for r in rows))};feasible=all(v['delta']<=1e-8 and max(v['short_max'].values())<=1e-8 for v in summaries.values());results.append(dict(config=dict(slope=slope,offset=offset,high=high),summary=summaries,feasible=feasible))
(OUT/'B-low-output-affine.json').write_text(json.dumps(results,indent=2));good=[r for r in results if r['feasible']];print('FEASIBLE',len(good),flush=True)
for r in sorted(good or results,key=lambda r:max(max(s['short_max'].values())+max(0,s['delta']) for s in r['summary'].values()))[:12]:print(r,flush=True)
