from prototypes import *
seed=541331
m,tr,va,_=dataset();splits={}
for b in range(3,11):
 d=batch(b);q=d['x'].astype('<f8').copy();q[q==0]=0.;bucket=np.array([int(hashlib.sha256(str(seed).encode()+row.tobytes()).hexdigest()[:16],16)/2**64 for row in q]);splits[b]=[subset(d,v) for v in (bucket<.32,(bucket>=.32)&(bucket<.4),bucket>=.4)]
old=json.loads((ROOT/f'output/robust_methods_v54_20261128/frozen-{seed}-v54/report.json').read_text());results={};protocol=dict(seed=seed,k=[2,4],pca=[0,8],nu=[3.,10.],amount=[.1,.25,.5],gate=['positive','confident'],scope='Source-only development screening on previously studied published labels; static corrections, no optimizer qualification yet')
(OUT/'prototype-protocol.json').write_text(json.dumps(protocol,indent=2))
for row in old:
 b=row['batch'];model=app.backend('A').load(ROOT/row['checkpoint']);train=combine_data=globals()['combine'] if False else None
 train=dict(x=np.concatenate([tr['x']]+[splits[j][0]['x'] for j in range(3,b+1)]),y=np.concatenate([tr['y']]+[splits[j][0]['y'] for j in range(3,b+1)]))
 tests=dict(current=splits[b][2],validation=dict(x=np.concatenate([va['x']]+[splits[j][1]['x'] for j in range(3,b+1)]),y=np.concatenate([va['y']]+[splits[j][1]['y'] for j in range(3,b+1)])))
 if b==10:tests.update({f'history-{j}':splits[j][2] for j in range(3,10)})
 parents={name:model.predict(d['x']) for name,d in tests.items()};parent_scores={name:app.measure('A',model,d,prediction=parents[name]) for name,d in tests.items()}
 for k in protocol['k']:
  for dim in protocol['pca']:
   state=fit(train['x'],train['y'],k,dim)
   for nu in protocol['nu']:
    for amount in protocol['amount']:
     for gate in protocol['gate']:
      name=f'k{k}-pca{dim}-nu{nu}-a{amount}-{gate}';entry=results.setdefault(name,dict(spec=dict(k=k,dim=dim,nu=nu,amount=amount,gate=gate),cases=[]))
      for label,d in tests.items():
       pred=combine(model,d['x'],parents[label],state,nu,amount,gate);score=app.measure('A',model,d,prediction=pred);entry['cases'].append(dict(batch=b,split=label,parent=parent_scores[label],candidate=score))
 (OUT/'prototype-results.json').write_text(json.dumps(results,indent=2));print(b,'screened',flush=True)
summary=[]
for name,r in results.items():
 cases=[c for c in r['cases'] if c['split']=='current'];hist=[c for c in r['cases'] if c['split'].startswith('history')];validation=[c for c in r['cases'] if c['split']=='validation'];agg={w:{metric:dict(mean=float(np.mean([c[w][metric] for c in cases])),worst=float(min(c[w][metric] for c in cases))) for metric in ['macro_f1','accuracy']} for w in ['parent','candidate']}
 passed=all(agg['candidate'][k][v]>=agg['parent'][k][v]-1e-12 for k in ['macro_f1','accuracy'] for v in ['mean','worst'])
 summary.append(dict(name=name,spec=r['spec'],passed=passed,aggregate=agg,current_regressions=sum(c['candidate']['macro_f1']<c['parent']['macro_f1']-1e-12 for c in cases),historical_regressions=sum(c['candidate']['macro_f1']<c['parent']['macro_f1']-1e-12 for c in hist),validation_regressions=sum(c['candidate']['macro_f1']<c['parent']['macro_f1']-1e-12 for c in validation)))
summary.sort(key=lambda r:(r['passed'],r['aggregate']['candidate']['macro_f1']['mean']),reverse=True);(OUT/'prototype-summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary[:5]),flush=True)
