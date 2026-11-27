import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:os.environ[k]='1'
import sys,argparse,numpy as np
p=argparse.ArgumentParser();p.add_argument('--source');p.add_argument('--checkpoint');p.add_argument('--data');p.add_argument('--output');a=p.parse_args();sys.path[:0]=[a.source,a.source+'/official-sdk']
import contest_submission as app
import source_robust_native as native,source_support_guard as guard,source_baseline_recovery as recovery
m=app.backend('C').load(a.checkpoint);x=np.load(a.data)['x'];raw=guard.reference(m,x,bounded=False);info=recovery.analyze(m,x);target,strong=recovery.fixed_target(m,x,raw)
np.savez(a.output,p=m.predict(x),single=np.array([m.predict(q[None])[0] for q in x]),native=m._predict_native(x),raw=raw,head=native.forecast(m,x),features=native.features(m,x,raw),recovery_features=recovery.features(m,x,raw),target=target,strong=strong,labels=info[0],z=info[1],distance=info[2])
