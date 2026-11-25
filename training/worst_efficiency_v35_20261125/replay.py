import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import sys,json,hashlib,time,argparse
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
p=argparse.ArgumentParser();p.add_argument('version');p.add_argument('key');p.add_argument('--scenario',default='dev2');p.add_argument('--rounds',type=int,default=10);args=p.parse_args();key=args.key
SRC=ROOT/'artifacts'/('contest-abc-'+args.version);BASE=ROOT/'output/worst_efficiency_v35_20261125';OUT=BASE/(args.version+'-'+key+'-'+args.scenario);OUT.mkdir(exist_ok=True)
sys.path[:0]=[str(SRC),str(SRC/'official-sdk')]
import contest_submission as app
import adaptive_policy as adaptive
from bounded_courses import run
protocol=json.loads((Path(__file__).parent/'protocol.json').read_text());spec=dict(dev1=protocol['development'][0],dev2=protocol['development'][1],confirm1=protocol['locked_confirmation'][0],confirm2=protocol['locked_confirmation'][1])[args.scenario]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
parent=ROOT/f'outputs/efficiency-v33-20261124/selected-{key}/checkpoint.npz';initial=sha(parent);m=app.backend(key).load(parent)
pack={'A':'cpu-a-guide-20261110-v1','B':'cpu-b-rul-20261110-v1','C':'cpu-c-guide-20261110-v1'}[key]
clean=[]
for split in ('train','validation'):
 with (ROOT/pack/'public'/f'{split}.jsonl').open() as f:clean.append(app.rows_data((json.loads(s) for s in f),m))
rng=np.random.default_rng(spec['seed']);d=clean[0]['x'].shape[1];mag=spec['magnitude'];gain=np.ones(d);offset=np.zeros(d)
if key=='A':
 gain=np.repeat(np.exp(rng.uniform(-mag,mag,16)),8);gain[np.arange(16)*8+1]=1.
elif key=='B':gain=np.exp(rng.uniform(-mag,mag,d))
else:
 offset=rng.uniform(-mag,mag,d)*clean[0]['x'].std(0)
 for i,path in enumerate(m.meta.get('raw_paths',m.meta['paths'])):
  if json.loads(path)[0][1]=='settings':offset[i]=0
shifted=[dict(data,x=data['x']*gain+offset) for data in clean]
initial_metrics=app.measure(key,m,clean[1]);history=[];records=[];started=time.monotonic();os.environ['CONTEST_WORK']=str(OUT/'workspace')
for i,stage in enumerate(protocol['stages'][:args.rounds],1):
 folder=OUT/str(i);folder.mkdir();data=shifted if stage=='shift' else clean;training,validation=data
 m=app.backend(key).load(parent);before=app.measure(key,m,validation);plans=app.plans_for(key,m,training);projection=app.policy.projection(training,validation)
 diagnosis=adaptive.diagnose(key,training,validation,before,history,**({'projection':projection} if args.version=='worst-efficiency-v35' else {}))
 if args.version in ('stage-recovery-v34','worst-efficiency-v35'):
  import stage_recovery
  plans=stage_recovery.offer(key,m,plans,diagnosis,history)
  if args.version=='worst-efficiency-v35':plans=stage_recovery.active_plans(key,m,plans,validation)
 assessment=app.policy.assessment(key,sha(parent),projection,plans,history,60.)
 assessment=adaptive.enrich(key,assessment,history,diagnosis,m)
 family=assessment['eligible_routes'][0] if assessment['eligible_routes'] else 'retain_parent';result=None;experiments=[]
 if family in plans:
  result,experiments=run(key,m,training,validation,plans[family],family,folder,assessment['route_seconds'][family],execute=app.execute,routes=lambda n:app.plans_for(key,n,training),load=app.backend(key).load,measure=app.measure,improves=app.improves,parent_sha256=sha(parent),projection=projection,diagnosis=diagnosis,round_index=i,plan_digest=app.policy.plan_digest)
 record=dict(round=i,family=family,parent_sha256=sha(parent),projection=projection,diagnosis=diagnosis,parent_validation=before,plan_sha256=app.policy.plan_digest(plans[family]) if family in plans else None,training=None if result is None else {k:v for k,v in result.items() if k not in ('trace','experiments')},experiments=experiments)
 history.append(record)
 if result and result['best_epoch']:parent=folder/'checkpoint.npz'
 m=app.backend(key).load(parent)
 record=dict(round=i,stage=stage,family=family,before=before,after=app.measure(key,m,validation),clean_anchor=app.measure(key,m,clean[1]),diagnosis=diagnosis,route_evidence=assessment['route_evidence'],training=record['training'],experiments=[dict(family=e['family'],accepted=e['accepted']) for e in experiments],checkpoint=str(parent.relative_to(ROOT)),sha256=sha(parent))
 records.append(record)
 report=dict(scope=protocol['scope'],version=args.version,key=key,scenario=args.scenario,initial_sha256=initial,initial=initial_metrics,rounds=records,seconds=time.monotonic()-started,protocol_sha256=sha(Path(__file__).parent/'protocol.json'))
 (OUT/'report.json').write_text(json.dumps(report,indent=2));(OUT/'history.json').write_text(json.dumps(history,indent=2));print(key,args.scenario,i,stage,family,record['before'],record['after'],flush=True)
print('COMPLETE',args.version,key,args.scenario,flush=True)
