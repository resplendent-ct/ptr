"""Real continuation training, deterministic route surrogate, score-aligned traces."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import sys,json,hashlib,time,argparse
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];P=argparse.ArgumentParser();P.add_argument('version');P.add_argument('key');P.add_argument('--scenario',default='dev2');P.add_argument('--flow',choices=['abrupt','gradual','recurring'],default='abrupt');P.add_argument('--tag',default='');args=P.parse_args();key=args.key
SRC=ROOT/'artifacts'/('contest-abc-'+args.version);OUT=ROOT/'output/source_envelope_v42_20261126'/(args.version+'-'+key+'-'+args.scenario+'-'+args.flow+args.tag);OUT.mkdir()
sys.path[:0]=[str(SRC),str(SRC/'official-sdk')]
import contest_submission as app,adaptive_policy as adaptive,stage_recovery as sr
from bounded_courses import run
from continuation_policy import regression_ranges
protocol=json.loads((Path(__file__).parent/'protocol.json').read_text());spec=dict(dev1=protocol['development'][0],dev2=protocol['development'][1],confirm1=protocol['confirmation'][0],confirm2=protocol['confirmation'][1],rejected1=protocol['rejected_confirmation'][0],rejected2=protocol['rejected_confirmation'][1])[args.scenario]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
if key in 'BC':
 origin=json.loads((ROOT/('output/report_optimization_v39_20261126/replay-report-recovery-v39-'+key+('-final' if key=='B' else '-matched')+'/report.json')).read_text());parent=ROOT/origin['rounds'][-1]['selected_checkpoint']
else:parent=ROOT/'outputs/efficiency-v33-20261124/selected-A/checkpoint.npz'
original=app.backend(key).load(parent)
pack={'A':'cpu-a-guide-20261110-v1','B':'cpu-b-rul-20261110-v1','C':'cpu-c-guide-20261110-v1'}[key];clean=[]
for split in ('train','validation'):
 with (ROOT/pack/'public'/f'{split}.jsonl').open() as f:clean.append(app.rows_data((json.loads(s) for s in f),original))
def changed(level,other=False):
 rng=np.random.default_rng(spec['seed']+(10000 if other else 0));d=clean[0]['x'].shape[1];mag=spec['magnitude']*level;g=np.ones(d);b=np.zeros(d)
 if key=='A':g=np.repeat(np.exp(rng.uniform(-mag,mag,16)),8);g[np.arange(16)*8+1]=1.
 elif key=='B':g=np.exp(rng.uniform(-mag,mag,d))
 else:
  b=rng.uniform(-mag,mag,d)*clean[0]['x'].std(0)
  for i,path in enumerate(original.meta.get('raw_paths',original.meta['paths'])):
   if json.loads(path)[0][1]=='settings':b[i]=0
 return [dict(data,x=data['x']*g+b) for data in clean]
regimes={'clean':clean,'shift':changed(1),'other':changed(1,True),**{f'gradual{j}':changed(j/4) for j in range(1,5)}}
schedules=dict(abrupt=['clean']*2+['shift']*4+['clean']*4,gradual=['clean']*2+[f'gradual{j}' for j in range(1,5)]+['clean']*4,recurring=['clean']*2+['shift']*2+['other']*2+['clean']*2+['shift']*2+['other']*2+['clean']*2)
initial_static=app.backend(key).load(ROOT/pack/'checkpoint.npz');initial_static_metrics={n:app.measure(key,initial_static,d[1]) for n,d in regimes.items()}
metric={'A':'accuracy','B':'mae','C':'rmse'}[key];reference=app.measure(key,original,clean[1]);static={n:app.measure(key,original,d[1]) for n,d in regimes.items()};history=[];records=[];seen={};started=time.monotonic();os.environ['CONTEST_WORK']=str(OUT/'workspace')
for i,stage in enumerate(schedules[args.flow],1):
 folder=OUT/str(i);folder.mkdir();training,validation=regimes[stage];m=app.backend(key).load(parent);before=app.measure(key,m,validation);short_before=regression_ranges(m.predict(validation['x']),validation['y'])[0] if key=='B' else None;plans=app.plans_for(key,m,training);projection=app.policy.projection(training,validation)
 diagnosis=adaptive.diagnose(key,training,validation,before,history,projection=projection);plans=sr.offer(key,m,plans,diagnosis,history);plans=sr.active_plans(key,m,plans,validation)
 assessment=adaptive.enrich(key,app.policy.assessment(key,sha(parent),projection,plans,history,60.),history,diagnosis,m)
 family=assessment['eligible_routes'][0] if assessment['eligible_routes'] else 'retain_parent';result=None;experiments=[];tick=time.monotonic();cpu=time.process_time()
 if family in plans:result,experiments=run(key,m,training,validation,plans[family],family,folder,assessment['route_seconds'][family],execute=app.execute,routes=lambda n:app.plans_for(key,n,training),load=app.backend(key).load,measure=app.measure,improves=app.improves,parent_sha256=sha(parent),projection=projection,diagnosis=diagnosis,round_index=i,plan_digest=app.policy.plan_digest)
 elapsed=time.monotonic()-tick;cpusec=time.process_time()-cpu
 record=dict(round=i,family=family,parent_sha256=sha(parent),projection=projection,diagnosis=diagnosis,parent_validation=before,plan_sha256=app.policy.plan_digest(plans[family]) if family in plans else None,training=None if result is None else {k:v for k,v in result.items() if k not in ('trace','experiments')},experiments=experiments);history.append(record)
 if result and result['best_epoch']:parent=folder/'checkpoint.npz'
 selected=app.backend(key).load(parent);after=app.measure(key,selected,validation)
 historical={name:dict(anchor=anchor,current=app.measure(key,selected,regimes[name][1])) for name,anchor in seen.items() if name!=stage}
 seen.setdefault(stage,after)
 gap=(reference[metric]-static[stage][metric]) if key=='A' else (static[stage][metric]-reference[metric]);gain=(after[metric]-static[stage][metric]) if key=='A' else (static[stage][metric]-after[metric]);G=gain/gap if gap>1e-8 else None
 row=dict(round=i,stage=stage,family=family,before=before,after=after,static=static[stage],provided_initial_static=initial_static_metrics[stage],proxy_reference=reference,proxy_gain=G,clean_anchor=app.measure(key,selected,clean[1]),historical=historical,training=record['training'],training_wall_seconds=elapsed,training_process_cpu_seconds=cpusec,experiments=[dict(family=e['family'],accepted=e['accepted']) for e in experiments],checkpoint=str(parent.relative_to(ROOT)),sha256=sha(parent))
 if key=='B':row['short_life']=dict(before=short_before,after=regression_ranges(selected.predict(validation['x']),validation['y'])[0])
 records.append(row);report=dict(scope=protocol['scope'],key=key,version=args.version,scenario=args.scenario,flow=args.flow,scenario_spec=spec,reference_kind=protocol['proxy_reference'],metric=metric,rounds=records,seconds=time.monotonic()-started)
 (OUT/'report.json').write_text(json.dumps(report,indent=2));(OUT/'history.json').write_text(json.dumps(history,indent=2));print(key,args.flow,i,stage,family,after,'G',G,flush=True)
print('COMPLETE',args.version,key,args.scenario,args.flow,flush=True)
