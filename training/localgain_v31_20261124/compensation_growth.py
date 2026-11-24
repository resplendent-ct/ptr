"""C source-fitted compensation ramp extension; identity migration + real Adam epochs."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import json,sys,hashlib
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[2];src=root/'artifacts/contest-abc-localgain-v31';sys.path[:0]=[str(src),str(src/'official-sdk')]
import contest_submission as app
out=root/'output/localgain_v31_20261124/C-growth';out.mkdir(exist_ok=True)
parent=root/'outputs/prototypes-v26-20261122/selected-C/checkpoint.npz';model=app.backend('C').load(parent)
def read(split):
 with (root/'cpu-c-guide-20261110-v1/public'/f'{split}.jsonl').open() as f:return app.rows_data((json.loads(l) for l in f),model)
train=read('train');val=read('validation');base=app.measure('C',model,val)
plans={f'growth_lr{rate}':dict(app.plans_for('C',model,train)['source_compensation'],learning_rate=rate,fixed_endpoint=False,max_epochs=12,min_epochs=12,patience=12) for rate in (1e-9,1e-7,1e-6)}
(out/'protocol.json').write_text(json.dumps(dict(parent=str(parent),parent_sha256=hashlib.sha256(parent.read_bytes()).hexdigest(),baseline=base,maximum=.25,ramp_epochs=20,plans=plans,gate='existing RMSE/MAE/NASA guards'),indent=2))
results=[]
for name,plan in plans.items():
 m=app.backend('C').load(parent);old=m.predict(val['x']);state=m.meta['source_compensation'];assert state['steps']==8 and state['strength']==.1
 state.update(maximum=.25,ramp_epochs=20);m.validate();np.testing.assert_array_equal(old,m.predict(val['x']))
 folder=out/name;folder.mkdir(exist_ok=True);r=app.execute('C',m,train,val,plan,folder,180)
 results.append(dict(name=name,**r));(folder/'result.json').write_text(json.dumps(r,indent=2));(out/'results.json').write_text(json.dumps(dict(baseline=base,trials=results),indent=2))
 print(json.dumps(dict(name=name,epochs=r['epochs'],best=r['best_epoch'],selected=r['selected'],last=r['trace'][-1]['metrics'])),flush=True)
