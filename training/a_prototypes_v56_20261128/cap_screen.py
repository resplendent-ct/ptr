from common import *
import a_source_residual as head
seed=541331;old=json.loads((ROOT/'output/robust_methods_v54_20261128/frozen-541331-v54/report.json').read_text());new=json.loads((OUT/'frozen-541331-candidate-bounded/report.json').read_text());m,tr,va,_=dataset();splits={}
for b in range(3,11):
 d=batch(b);q=d['x'].astype('<f8').copy();q[q==0]=0.;bucket=np.array([int(hashlib.sha256(str(seed).encode()+row.tobytes()).hexdigest()[:16],16)/2**64 for row in q]);splits[b]=[subset(d,v) for v in (bucket<.32,(bucket>=.32)&(bucket<.4),bucket>=.4)]
results={str(cap):[] for cap in [1.5,2.,3.,5.]}
for row,prior in zip(new,old):
 b=row['batch'];m=app.backend('A').load(ROOT/row['checkpoint']);parent=app.backend('A').load(ROOT/prior['checkpoint']);tests=dict(current=splits[b][2],validation=dict(x=np.concatenate([va['x']]+[splits[j][1]['x'] for j in range(3,b+1)]),y=np.concatenate([va['y']]+[splits[j][1]['y'] for j in range(3,b+1)])))
 if b==10:tests.update({f'history-{j}':splits[j][2] for j in range(3,11)})
 for name,d in tests.items():
  base=m._predict_without_source_residual(d['x']);s=m.meta['a_source_residual'];delta=min(1,s['steps']/s['ramp_epochs'])*head.basis(m,d['x'])@m.params['ars_coef'];delta-=delta.mean(1,keepdims=True);protected=np.asarray(s['class_counts'])<s['minimum_class_support'];valid=np.all(d['x'][:,s['positive_indices']]>0,axis=1)
  for cap in results:
   z=head.softmax(np.log(np.clip(base,1e-8,1))+np.clip(delta,-.5*np.log(float(cap)),.5*np.log(float(cap))));hold=protected[base.argmax(1)]|protected[z.argmax(1)]|~valid;z[hold]=base[hold];results[cap].append(dict(batch=b,split=name,parent=metrics(parent,d),candidate=app.measure('A',m,d,prediction=z)))
(OUT/'cap-results.json').write_text(json.dumps(results,indent=2));summary={}
for cap,cases in results.items():
 agg={scope:{who:{metric:dict(mean=float(np.mean([r[who][metric] for r in cases if r['split']==scope or (scope=='history' and r['split'].startswith('history'))])),worst=float(min(r[who][metric] for r in cases if r['split']==scope or (scope=='history' and r['split'].startswith('history'))))) for metric in ['macro_f1','accuracy']} for who in ['parent','candidate']} for scope in ['current','history']};passed=all(agg[s]['candidate'][k][a]>=agg[s]['parent'][k][a]-1e-12 for s in agg for k in ['macro_f1','accuracy'] for a in ['mean','worst']);summary[cap]=dict(passed=passed,aggregate=agg)
(OUT/'cap-summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)
