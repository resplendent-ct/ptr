exec(open(__file__.replace('probe_cap.py','../baseline_guard_v46_20261127/common.py')).read().replace("SRC=ROOT/'artifacts/contest-abc-baseline-guard-v46'","SRC=ROOT/'artifacts/contest-abc-robust-native-v47'").replace("OUT=ROOT/'output/baseline_guard_v46_20261127'","OUT=ROOT/'output/robust_native_v47_20261127'"))
import source_robust_native as native
b,old,d=load();m=app.backend('C').load(OUT/'best-probe-checkpoint.npz');original=native.forecast
for cap in [250,277,300,318,350,374]:
 native.forecast=lambda model,x,raw=None:np.minimum(cap,original(model,x,raw))
 scores={}
 for kind,seed,mag in [('clean',184027,0),('sparse',184027,.015)]:
  q=transform(d['validation']['x'],d['train']['x'],b,seed,mag,kind);scores[kind]=metrics(m.predict(q),d['validation']['y'])
 print(cap,scores,flush=True)
