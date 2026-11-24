"""Predeclared local continuation search; no platform/remote/model calls."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[name]='1'
import argparse,json,sys,time,hashlib
from pathlib import Path
root=Path(__file__).resolve().parents[2];source=root/'artifacts/contest-abc-localgain-v31';sys.path[:0]=[str(source),str(source/'official-sdk')]
import contest_submission as app
parser=argparse.ArgumentParser();parser.add_argument('key',choices=['A','B','C']);args=parser.parse_args();key=args.key
out=root/'output/localgain_v31_20261124'/(key+'-phase3');out.mkdir(exist_ok=True)
parent=root/'outputs/prototypes-v26-20261122'/f'selected-{key}/checkpoint.npz';model=app.backend(key).load(parent)
package={'A':'cpu-a-guide-20261110-v1','B':'cpu-b-rul-20261110-v1','C':'cpu-c-guide-20261110-v1'}[key]
data=[]
for split in ('train','validation'):
 with (root/package/'public'/f'{split}.jsonl').open() as f:data.append(app.rows_data((json.loads(l) for l in f),model))
training,validation=data;base=app.measure(key,model,validation);routes=app.plans_for(key,model,training);plans={}
if key!='B':raise ValueError('This probe is B only')
common=dict(next(iter(routes.values())),fixed_endpoint=False,max_epochs=48,min_epochs=12,patience=12,noise=0.,dropout=0.,saturation_weight=0.)
for rate in (1e-6,1e-5,1e-4):
 for weight in (3.,10.):
  plans[f'tail_lr{rate}_weight{weight}']=dict(common,learning_rate=rate,residual_learning_rate=rate,huber_delta=.05,late_threshold=240.,late_over_weight=weight)
protocol=dict(scope='full public validation, repeatedly used development set; not hidden evaluation',key=key,parent_sha256=hashlib.sha256(parent.read_bytes()).hexdigest(),parent_metrics=base,train_rows=len(training['y']),validation_rows=len(validation['y']),plans=plans,selection='existing parent-relative gates; retain parent on no feasible improvement')
(out/'protocol.json').write_text(json.dumps(protocol,indent=2));print(json.dumps(dict(key=key,baseline=base,plans=list(plans))),flush=True)
results=[]
for name,plan in plans.items():
 model=app.backend(key).load(parent);folder=out/name;folder.mkdir(exist_ok=True)
 started=time.monotonic();r=app.execute(key,model,training,validation,plan,folder,180)
 result=dict(name=name,wall_seconds=time.monotonic()-started,**r);results.append(result)
 (folder/'result.json').write_text(json.dumps(result,indent=2));(out/'results.json').write_text(json.dumps(dict(protocol=protocol,trials=results),indent=2))
 print(json.dumps(dict(key=key,route=name,seconds=result['seconds'],epochs=r['epochs'],best_epoch=r['best_epoch'],selected=r['selected'],last=r['trace'][-1]['metrics'] if r['trace'] else None)),flush=True)
