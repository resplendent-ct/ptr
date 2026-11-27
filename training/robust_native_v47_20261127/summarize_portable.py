import json,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'output/robust_native_v47_20261127';SRC=ROOT/'artifacts/contest-abc-robust-native-v47';read=lambda n:json.loads((OUT/n).read_text())
s=dict(scope='Public validation observations, source-only fitted heads, deterministic planner replay; not hidden platform scores.',production_checkpoint_sha256=hashlib.sha256((OUT/'linux-production-checkpoint.npz').read_bytes()).hexdigest(),evaluation={})
for name in ['linux-development-results.json','linux-confirmation-results.json','portable-fresh-results.json']:
 evidence=read(name);assert evidence['checkpoint_sha256']==s['production_checkpoint_sha256'];rows=evidence['cases'];bad=[];agg={}
 for r in rows:
  if r['metrics']['v47']['rmse']>r['metrics']['baseline']['rmse']+1e-9:bad.append(r)
 for key in ['baseline','v45','v47']:
  drift=[r for r in rows if r['kind']!='clean'];agg[key]=dict(mean_rmse=float(np.mean([r['metrics'][key]['rmse'] for r in drift])),worst_rmse=max(r['metrics'][key]['rmse'] for r in drift),mean_nasa=float(np.mean([r['metrics'][key]['nasa_score'] for r in drift])),clean=next(r['metrics'][key] for r in rows if r['kind']=='clean'))
 s['evaluation'][name]=dict(cases=len(rows),baseline_failures=len(bad),previous_baseline_failures=sum(r['metrics']['v45']['rmse']>r['metrics']['baseline']['rmse']+1e-9 for r in rows),failure_cases=bad,aggregate=agg)
s['sdk']={}
for version in ['resource-recovery-v45','robust-native-v47']:
 folder='sdk-robust-native-v47-stable-C-portable' if version=='robust-native-v47' else 'sdk-resource-recovery-v45-C-confirm2'
 rows=read(folder+'/report.json')['rounds'];assert len(rows)==10
 s['sdk'][version]=dict(mean_rmse=float(np.mean([r['after']['rmse'] for r in rows])),worst_rmse=max(r['after']['rmse'] for r in rows),mean_nasa=float(np.mean([r['after']['nasa_score'] for r in rows])),training_cpu=sum(r['training_process_cpu_seconds'] for r in rows),wall_seconds=sum(r['training_wall_seconds'] for r in rows),recovery_cpu=sum(r['training_process_cpu_seconds'] for r in rows if r['round'] in (3,5)),state_bytes=sum(r['upload_bytes']['state'] for r in rows),candidate_bytes=sum(r['upload_bytes']['candidate'] for r in rows),peak_rss=max(r['harness_peak_rss_bytes'] for r in rows),max_effective_parameters=max(r['effective_parameters'] for r in rows),max_checkpoint_bytes=max(r['checkpoint_bytes'] for r in rows),baseline_failures=sum(r['after']['rmse']>r['original_baseline']['rmse']+1e-9 for r in rows),rounds=rows)
a=s['sdk']['resource-recovery-v45'];b=s['sdk']['robust-native-v47'];s['sdk_changes_percent']={k:100*(b[k]/a[k]-1) for k in ['mean_rmse','worst_rmse','mean_nasa','training_cpu','recovery_cpu','wall_seconds','state_bytes','candidate_bytes','peak_rss']}
s['accuracy_ready']=all(x['baseline_failures']==0 and x['aggregate']['v47']['mean_rmse']<=x['aggregate']['v45']['mean_rmse'] and x['aggregate']['v47']['worst_rmse']<=x['aggregate']['v45']['worst_rmse'] and x['aggregate']['v47']['mean_nasa']<=x['aggregate']['v45']['mean_nasa'] for x in s['evaluation'].values()) and b['baseline_failures']==0 and b['mean_rmse']<=a['mean_rmse'] and b['worst_rmse']<=a['worst_rmse']
s['resource_ready']=b['training_cpu']<=a['training_cpu'] and b['recovery_cpu']<=a['recovery_cpu'] and b['state_bytes']<=a['state_bytes']
linux=read('sdk-robust-native-v47-stable-C-linux/report.json')['rounds'];assert len(linux)==10
s['linux_sdk']=dict(rounds=linux,mean_rmse=float(np.mean([r['after']['rmse'] for r in linux])),worst_rmse=max(r['after']['rmse'] for r in linux),baseline_failures=sum(r['after']['rmse']>r['original_baseline']['rmse']+1e-9 for r in linux))
s['accuracy_ready']=s['accuracy_ready'] and s['linux_sdk']['baseline_failures']==0 and s['linux_sdk']['mean_rmse']<=a['mean_rmse'] and s['linux_sdk']['worst_rmse']<=a['worst_rmse']
s['portable_features']=read('stable-cross-platform-features.json')
s['accuracy_ready']=s['accuracy_ready'] and s['portable_features']['passed']
s['timing_scope']='Same-host Mac native SDK comparison; Linux replay is a separate functional verification, not mixed into timing percentages.'
s['total_public_cases']=sum(v['cases'] for v in s['evaluation'].values())
(OUT/'summary.json').write_text(json.dumps(s,ensure_ascii=False,indent=2));print(json.dumps({k:v for k,v in s.items() if k not in ['sdk','evaluation']},indent=2));print({k:(v['cases'],v['baseline_failures'],v['aggregate']) for k,v in s['evaluation'].items()})
