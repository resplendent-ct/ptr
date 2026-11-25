import json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'output/worst_efficiency_v35_20261125';SRC=ROOT/'artifacts/contest-abc-worst-efficiency-v35'
versions=('stage-recovery-v34','worst-efficiency-v35')
result=dict(scope='Controlled synthetic stress on repeatedly reused public data, not hidden scores. Confirmation uses new transform parameters on the same data.',cases={},resource={},formal_submission_authorized=True,formal_runs_started=0)
for scenario in ('dev2','confirm1','confirm2'):
 result['cases'][scenario]={}
 for key in 'ABC':
  metric={'A':'accuracy','B':'mae','C':'rmse'}[key];cases={}
  for version in versions:
   path=OUT/(f'sdk-{version}-{key}/report.json' if scenario=='dev2' else f'{version}-{key}-{scenario}/report.json');r=json.loads(path.read_text());r.setdefault('initial',r['rounds'][0]['before']);assert len(r['rounds'])==10
   initial=r['initial'][metric];eligible=lambda x:x>=initial-.01-1e-12 if key=='A' else x<=initial*1.03+1e-9;worst=min if key=='A' else max;stages={}
   for stage in ('shift','return'):
    rows=[x for x in r['rounds'] if x['stage']==stage]
    recovery=0 if eligible(rows[0]['before'][metric]) else next((i for i,x in enumerate(rows,1) if eligible(x['after'][metric])),None)
    stages[stage]=dict(at_switch=rows[0]['before'][metric],first_after=rows[0]['after'][metric],last_after=rows[-1]['after'][metric],recovery_rounds=recovery,censored=recovery is None,observed_rounds=len(rows),worst_post=worst(x['after'][metric] for x in rows))
   cases[version]=dict(initial=r['initial'],stages=stages,metric=metric,worst_post=worst(x['after'][metric] for x in r['rounds']),worst_including_switch=worst(x[a][metric] for x in r['rounds'] for a in ('before','after')),epochs=sum((x['training'] or {}).get('epochs',0) for x in r['rounds']),clean_metrics_equal=all(x['clean_anchor']==r['initial'] for x in r['rounds']),source=str(path.relative_to(ROOT)))
   if version==versions[1]:assert cases[version]['clean_metrics_equal']
  result['cases'][scenario][key]=cases
for key in 'ABC':
 resource={}
 for version in versions:
  r=json.loads((OUT/f'sdk-{version}-{key}/report.json').read_text());rows=r['rounds'];assert len(rows)==10
  resource[version]=dict(train_wall_seconds=sum(x['training_wall_seconds'] for x in rows),train_process_cpu_seconds=sum(x['training_process_cpu_seconds'] for x in rows),episode_seconds=r['seconds'],state_upload_bytes=sum(x['upload_bytes']['state'] for x in rows),candidate_upload_bytes=sum(x['upload_bytes']['candidate'] for x in rows),context_bytes=sum(x['context_bytes'] for x in rows),epochs=sum((x['training'] or {}).get('epochs',0) for x in rows),model_calls=len(rows),projection_hashes=[x['projection'] for x in rows],worst_post=(min if key=='A' else max)(x['after'][{'A':'accuracy','B':'mae','C':'rmse'}[key]] for x in rows))
 assert resource[versions[0]]['projection_hashes']==resource[versions[1]]['projection_hashes']
 before,after=[resource[v] for v in versions];resource['wall_reduction_fraction']=1-after['train_wall_seconds']/before['train_wall_seconds'];resource['cpu_reduction_fraction']=1-after['train_process_cpu_seconds']/before['train_process_cpu_seconds']
 for v in versions:resource[v].pop('projection_hashes')
 result['resource'][key]=resource
manifest=json.loads((OUT/'confirmation-freeze.json').read_text());result['confirmation_algorithm_unchanged']=all(hashlib.sha256((SRC/name).read_bytes()).hexdigest()==digest for name,digest in manifest['source'].items());assert result['confirmation_algorithm_unchanged']
result['resource_scope']='Sequential 10-round official SDK replay for each version and task, same data/seed/magnitude. Real training, simulated planner/host, no paid calls. Initial data synthesis excluded. Includes data loading, local wire serialization, state roundtrips. Single paired run; no hidden resource score inference.'
(OUT/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result['resource'],indent=2))
