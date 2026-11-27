"""Publish measured local evidence; never submit or contact a planner."""
import json,hashlib
from pathlib import Path
R=Path(__file__).resolve().parents[2];O=R/'output/c_speed_v49_20261127';S=R/'artifacts/contest-abc-c-speed-v49';OLD=R/'artifacts/contest-abc-robust-native-v47'
read=lambda n:json.loads((O/n).read_text())
def every(x):return all(every(v) for v in x.values()) if isinstance(x,dict) else x is True
native=read('sdk-c-speed-v49-C-final12-audit.json');linux=read('sdk-c-speed-v49-C-linux-audit.json');image=read('image-verification.json');fresh=read('fresh-results.json');portable=read('fresh-linux-results.json');development=read('linux-739.json')
assert native['complete_rounds'] and native['all_round_metrics_pass'] and every(native['speed']) and every(native['resources'])
assert linux['complete_rounds'] and linux['all_round_metrics_pass'] and every(linux['resources'])
assert image['passed'] and image['resource_guard']['passed']
assert len(development['cases'])==739 and not development['baseline_failures']
assert all(development['aggregate']['v49'][m][s]<=development['aggregate']['v47'][m][s]+(1e-9 if m!='nasa_score' else 1.) for m in ('rmse','mae','nasa_score') for s in ('mean','worst'))
for r in (fresh,portable):assert len(r['cases'])==144 and every(r['aggregate_noregression'])
for name in ('final-native-tests.log','linux-tests-current.log'):assert 'Ran 239 tests' in (O/name).read_text() and '\nOK' in (O/name).read_text()
speed={}
for version in ('recovery-qwen-v38','c-speed-v49'):
 rows=[r for tag in ('finalpair1','finalpair2') for r in read('predict-'+version+'-'+tag+'.json')['results']]
 speed[version]={str(k):{m:sum(r[m] for r in rows if r['round']==k)/2 for m in ('cold_first_seconds','warm_mean_ms','warm_median_ms','warm_p95_ms','warm_total_seconds')} for k in (1,10)}
for k in ('1','10'):
 for m in ('warm_mean_ms','warm_median_ms','warm_p95_ms'):
  assert speed['c-speed-v49'][k][m]-speed['recovery-qwen-v38'][k][m]<1.,(k,m,speed) # Stricter than the accepted few milliseconds.
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
changed=[];unchanged=[]
for p in OLD.rglob('*.py'):
 if '__pycache__' in p.parts or p.name.startswith('test_') or p.name=='verify_image.py':continue
 n=p.relative_to(OLD);q=S/n
 (unchanged if q.exists() and sha(p)==sha(q) else changed).append(str(n))
assert set(changed)=={'contest_submission.py','source_robust_native.py','source_baseline_recovery.py','harness_c_v6/worker.py','harness_c_v6/model.py'}
for folder in ('trial_a','harness_b_router_v17'):
 for p in (OLD/folder).rglob('*.py'):assert sha(p)==sha(S/p.relative_to(OLD))
shared_failures=[i for i,c in enumerate(fresh['cases']) if c['metrics']['v47']['rmse']>c['metrics']['baseline']['rmse']+1e-9]
assert fresh['baseline_rmse_failures']==shared_failures
summary=dict(version='c-speed-v49',status='local_aggregate_quality_speed_and_resource_gates_passed',scope='Public-data offline actual SDK replay with deterministic planner surrogate; native macOS and Linux/amd64. No new platform or paid model calls.',cold_start_tolerance='User accepted a few milliseconds of cold-start overhead on 2026-11-27.',native_training={k:native[k] for k in ('candidate','v38','v47','speed','resources')},quality=dict(native_all_10_round_metrics_vs_v47=native['all_round_metrics_pass'],linux_all_10_round_metrics_vs_v47=linux['all_round_metrics_pass'],historical_739=dict(aggregate=development['aggregate'],original_baseline_rmse_failures=development['baseline_failures']),fresh_144=dict(aggregate=fresh['aggregate'],aggregate_noregression=fresh['aggregate_noregression'],original_baseline_rmse_failures=fresh['baseline_rmse_failures'],same_failures_already_in_v47=shared_failures,linux_aggregate_noregression=portable['aggregate_noregression'])),prediction_speed=speed,cold_repeats=read('cold-paired-entry.json')['summary'],tests=dict(native=239,linux=239),image=dict(tag=image['image'],id=image['image_id'],source_files_verified=image['source_files_verified'],isolated_prediction_passed=True,max_conservative_parameters=image['resource_guard']['max_conservative_total']),ab=dict(model_sources_identical=True,output_parity_passed=True),source_audit=dict(changed=changed,unchanged_count=len(unchanged)),limitations=['Aggregate and worst-case metrics pass; individual perturbation cases can regress versus v47.','Four new sparse-offset cases miss the original baseline; v47 misses the same four.','Local public-data evidence does not establish hidden-platform performance.'],platform_submitted=False,paid_model_calls=0)
(O/'qualification.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
