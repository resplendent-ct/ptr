exec(open(__file__.replace('probe_risk_training.py','../baseline_guard_v46_20261127/common.py')).read().replace("SRC=ROOT/'artifacts/contest-abc-baseline-guard-v46'","SRC=ROOT/'artifacts/contest-abc-robust-native-v47'").replace("OUT=ROOT/'output/baseline_guard_v46_20261127'","OUT=ROOT/'output/robust_native_v47_20261127'"))
from harness_c_v6 import worker
from validation_workspace import NativeC
b,old,d=load();m=app.backend('C').load(OUT/'best-probe-checkpoint.npz');plan=app.plans_for('C',m,d['train'])['clean_polish'];plan.update(learning_rate=.0002,late_over_weight=3.,late_threshold=150.,late_ramp_epochs=0)
q=transform(d['validation']['x'],d['train']['x'],b,184027,.015,'sparse');queries={'clean':d['validation']['x'],'sparse':q};vi=np.array(m.meta['source_support_guard']['condition']['sensor_indices']);res=np.array(m.meta['source_robust_native']['source_resolution']);qr=q.copy();use=res>0;qr[:,vi[use]]=np.rint(qr[:,vi[use]]/res[use])*res[use];queries['quantized']=qr
spaces={k:NativeC(m,v,plan) for k,v in queries.items()};ready=worker.prepare_training(m,d['train'],plan);rows=[];best=float('inf')
for i in range(65):
 scores={k:metrics(s.predict(m),d['validation']['y']) for k,s in spaces.items()};rows.append(dict(epoch=i,scores=scores))
 if i%4==0:print(i,{k:round(v['rmse'],5) for k,v in scores.items()},scores['clean']['nasa_score'],flush=True)
 if scores['clean']['rmse']<best and scores['clean']['nasa_score']<=2570832662.4293933:
  best=scores['clean']['rmse'];m.save(OUT/'risk-probe-checkpoint.npz');(OUT/'risk-probe-best.json').write_text(json.dumps(rows[-1],indent=2))
 (OUT/'risk-probe-results.json').write_text(json.dumps(rows,indent=2))
 worker.fit_epoch(m,d['train'],plan,prepared=ready)
print('DONE',best,flush=True)
