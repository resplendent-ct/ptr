import stream_contract as v
import json,copy,numpy as np
app=v.app;ROOT=v.ROOT;OUT=v.OUT
r=json.loads((OUT/'sdk-robust-native-v47-fast-C-final/report.json').read_text());cp=ROOT/r['rounds'][-1]['checkpoint'];m=app.backend('C').load(cp)
clean=v.contract.spaced(v.contract.rows(ROOT/'cpu-c-guide-20261110-v1/public/validation.jsonl'),24);rows=copy.deepcopy(clean)
for factor in [.97,1.04]:
 changed=copy.deepcopy(clean)
 for row in changed:row['inputs']['sensors']=[x*factor for x in row['inputs']['sensors']]
 rows+=changed
for i,row in enumerate(rows):row['id']='stream-'+str(i)
x=app.rows_data(rows,m)['x'];batch=m.predict(x);single=np.array([m.predict(q[None])[0] for q in x]);ids=np.flatnonzero(abs(batch-single)>1e-8)
print('DIFF',[(int(i),batch[i],single[i]) for i in ids],flush=True)
np.savez(OUT/'stream-diagnosis.npz',x=x,batch=batch,single=single)
import source_robust_native as native,source_support_guard as guard,source_baseline_recovery as recovery
for model,label in [(m,'final'),(app.backend('C').load(OUT/'production-checkpoint.npz'),'initial')]:
 b=model._predict_native(x);si=np.array([model._predict_native(q[None])[0] for q in x]);print(label,'nativeDIFF',[(int(i),b[i],si[i]) for i in np.flatnonzero(abs(b-si)>1e-8)])
 f=native.forecast(model,x);fs=np.array([native.forecast(model,q[None])[0] for q in x]);print(label,'forecastDIFF',[(int(i),f[i],fs[i]) for i in np.flatnonzero(abs(f-fs)>1e-8)])
 for i in ids:
  raw=guard.reference(model,x,bounded=False);raw1=guard.reference(model,x[i:i+1],bounded=False);fb=native.features(model,x,raw);f1=native.features(model,x[i:i+1],raw1);print(label,int(i),'featuremax',np.max(abs(fb[i]-f1[0])),'which',np.flatnonzero(fb[i]!=f1[0]).tolist())
