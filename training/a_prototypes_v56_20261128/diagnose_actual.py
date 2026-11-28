from common import *
seed=541331;report=json.loads((OUT/'frozen-541331-candidate-bounded/report.json').read_text());m=app.backend('A').load(ROOT/report[-1]['checkpoint']);old_report=json.loads((ROOT/'output/robust_methods_v54_20261128/frozen-541331-v54/report.json').read_text());old=app.backend('A').load(ROOT/old_report[-1]['checkpoint'])
for b in range(3,11):
 d=batch(b);q=d['x'].astype('<f8').copy();q[q==0]=0;bucket=np.array([int(hashlib.sha256(str(seed).encode()+row.tobytes()).hexdigest()[:16],16)/2**64 for row in q]);d=subset(d,bucket>=.4)
 before=old.predict(d['x']);now=m.predict(d['x']);native=m._predict_without_source_residual(d['x']);print(b,{label:app.measure('A',m,d,prediction=p) for label,p in [('old',before),('new',now),('without_residual',native)]})
