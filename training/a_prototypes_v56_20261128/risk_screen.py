from common import *
import a_source_residual as head

def key_and_candidate(m,x):
 s=m.meta['a_source_residual'];base=m._predict_without_source_residual(x);candidate=head.combine(m,x,base);old=base.argmax(1);new=candidate.argmax(1);z=head.features(m,x);center=m.params['ars_centers'].reshape(6,4,24)[old];var=m.params['ars_variance'][old];cluster=np.sum((z[:,None,:]-center)**2/var[:,None,:],axis=2).argmin(1);two=np.partition(base,-2,axis=1)[:,-2:];gap=two.max(1)-two.min(1);confidence=np.searchsorted([.2,.5],gap);code=((old*4+cluster)*6+new)*3+confidence
 return code,base,candidate

def fit_gate(m,d):
 code,base,pred=key_and_candidate(m,d['x']);old=base.argmax(1);new=pred.argmax(1);win=(new==d['y'])&(old!=d['y']);loss=(old==d['y'])&(new!=d['y']);wins=np.bincount(code,weights=win,minlength=432);losses=np.bincount(code,weights=loss,minlength=432);events=wins+losses;allowed=(events>=8)&((wins-losses)>=2*np.sqrt(events));return allowed,dict(events=events.tolist(),wins=wins.tolist(),losses=losses.tolist(),allowed=int(allowed.sum()))

if __name__=='__main__':
 seed=541331;old=json.loads((ROOT/'output/robust_methods_v54_20261128/frozen-541331-v54/report.json').read_text());new=json.loads((OUT/'frozen-541331-candidate-bounded/report.json').read_text());m,tr,va,_=dataset();splits={}
 for b in range(3,11):
  d=batch(b);q=d['x'].astype('<f8').copy();q[q==0]=0.;bucket=np.array([int(hashlib.sha256(str(seed).encode()+row.tobytes()).hexdigest()[:16],16)/2**64 for row in q]);splits[b]=[subset(d,v) for v in (bucket<.32,(bucket>=.32)&(bucket<.4),bucket>=.4)]
 rows=[];fits=[]
 for row,prior in zip(new,old):
  b=row['batch'];m=app.backend('A').load(ROOT/row['checkpoint']);parent=app.backend('A').load(ROOT/prior['checkpoint']);train=combine([tr]+[splits[j][0] for j in range(3,b+1)]);allowed,proof=fit_gate(m,train);fits.append(dict(batch=b,proof=proof));tests=dict(current=splits[b][2],validation=combine([va]+[splits[j][1] for j in range(3,b+1)]))
  if b==10:tests.update({f'history-{j}':splits[j][2] for j in range(3,11)})
  for name,d in tests.items():
   code,base,pred=key_and_candidate(m,d['x']);p=np.where(allowed[code,None],pred,base);rows.append(dict(batch=b,split=name,active=int(allowed[code].sum()),parent=metrics(parent,d),candidate=app.measure('A',m,d,prediction=p)))
 aggregate={scope:{who:{metric:dict(mean=float(np.mean([r[who][metric] for r in rows if r['split']==scope or (scope=='history' and r['split'].startswith('history'))])),worst=float(min(r[who][metric] for r in rows if r['split']==scope or (scope=='history' and r['split'].startswith('history'))))) for metric in ['macro_f1','accuracy']} for who in ['parent','candidate']} for scope in ['current','history']};passed=all(aggregate[s]['candidate'][k][a]>=aggregate[s]['parent'][k][a]-1e-12 for s in aggregate for k in ['macro_f1','accuracy'] for a in ['mean','worst']);result=dict(passed=passed,aggregate=aggregate,rows=rows,fits=fits);(OUT/'risk-screen.json').write_text(json.dumps(result,indent=2));print(json.dumps(dict(passed=passed,aggregate=aggregate)),flush=True)
