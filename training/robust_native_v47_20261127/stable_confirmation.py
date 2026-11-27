exec(open(__file__.replace('stable_confirmation.py','../baseline_guard_v46_20261127/common.py')).read().replace("SRC=ROOT/'artifacts/contest-abc-baseline-guard-v46'","SRC=ROOT/'artifacts/contest-abc-robust-native-v47-stable'").replace("OUT=ROOT/'output/baseline_guard_v46_20261127'","OUT=ROOT/'output/robust_native_v47_20261127'"))
import time,hashlib
b,old,d=load();m=app.backend('C').load(OUT/'stable-production-checkpoint.npz');oldout=ROOT/'output/baseline_guard_v46_20261127';cases=json.loads((OUT/'stable-confirmation-freeze.json').read_text())['cases']
checkpoint_sha=hashlib.sha256((OUT/'stable-production-checkpoint.npz').read_bytes()).hexdigest();assert checkpoint_sha==json.loads((OUT/'stable-confirmation-freeze.json').read_text())['checkpoint_sha256']
rows=[];tick=time.process_time()
for i,r in enumerate(cases):
 q=transform(d['validation']['x'],d['train']['x'],b,r['seed'],r['magnitude'],r['kind'],r['legacy'])
 if r.get('quantized'):
  q=q.copy();vi=np.array(m.meta['source_support_guard']['condition']['sensor_indices']);res=np.array(m.meta['source_robust_native']['source_resolution']);use=res>0;q[:,vi[use]]=np.rint(q[:,vi[use]]/res[use])*res[use]
 p=m.predict(q)
 row={k:r[k] for k in ['seed','magnitude','kind','legacy','quantized']};row['metrics']={'baseline':metrics(b.predict(q),d['validation']['y']),'v45':metrics(old.predict(q),d['validation']['y']),'v47':metrics(p,d['validation']['y'])};rows.append(row)
 if i%25==0:print(i,row,flush=True)
 (OUT/'stable-confirmation-results.json').write_text(json.dumps(dict(cases=rows,cpu=time.process_time()-tick,checkpoint_sha256=checkpoint_sha),indent=2))
print('DONE',len(rows),'bad',sum(r['metrics']['v47']['rmse']>r['metrics']['baseline']['rmse']+1e-9 for r in rows),flush=True)
