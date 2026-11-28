from pathlib import Path
import json,hashlib
R=Path(__file__).resolve().parents[2];O=R/'output/a_prototypes_v56_20261128';S=R/'artifacts/contest-abc-a-residual-v56'
read=lambda n:json.loads((O/n).read_text())
def comparison(a,b):
 out={}
 for mode in ('current','historical'):
  out[mode]={}
  for metric in ('macro_f1','accuracy'):
   x=[r['current'][metric] for r in a] if mode=='current' else [v[metric] for v in a[-1]['historical'].values()]
   y=[r['current'][metric] for r in b] if mode=='current' else [v[metric] for v in b[-1]['historical'].values()]
   out[mode][metric]=dict(old_mean=sum(x)/len(x),new_mean=sum(y)/len(y),old_worst=min(x),new_worst=min(y),regressions=sum(v<u-1e-12 for u,v in zip(x,y)),max_drop=max([0]+[u-v for u,v in zip(x,y)]),aggregate_passed=sum(y)>=sum(x)-1e-12 and min(y)>=min(x)-1e-12)
 return out
sdk={}
for tag,suffix in [('native',''),('linux','-linux')]:
 a=read(f'sdk-baseline{suffix}/report.json');b=read(f'sdk-candidate-bounded{suffix}/report.json');assert len(a)==len(b)==2
 sdk[tag]=dict(comparison=comparison(a,b),final_old=a[-1]['current'],final_new=b[-1]['current'],old_round_seconds=[r['wall_seconds'] for r in a],new_round_seconds=[r['wall_seconds'] for r in b],max_parameters=max(r['learned_parameters'] for r in b),max_checkpoint_bytes=max(r['checkpoint_bytes'] for r in b),max_rss_bytes=max(r['peak_rss_bytes'] for r in b))
assert sdk['native']['comparison']==sdk['linux']['comparison']
protocol=read('late-fresh-protocol.json')
for label,files in protocol['source_hashes'].items():
 src=R/'artifacts'/('contest-abc-conditional-recovery-v55' if label=='baseline' else 'contest-abc-a-residual-v56');assert all(hashlib.sha256((src/n).read_bytes()).hexdigest()==v for n,v in files.items())
locked=read('bc-lock.json');old=R/'artifacts/contest-abc-conditional-recovery-v55';assert all(hashlib.sha256((old/n).read_bytes()).hexdigest()==h for n,h in locked['source_sha256'].items())
ver=read('image-verification.json');assert ver['passed'];tests={}
for env in ('native','linux'):
 log=(O/f'{env}-tests-final.log').read_text();assert 'Ran 265 tests' in log and log.rstrip().endswith('OK');tests[env]=dict(passed=True,count=265)
fresh=read('late-fresh-comparison.json');clean_pass=all(v['aggregate_passed'] for row in fresh.values() for mode in row.values() for v in mode.values()) and all(v['aggregate_passed'] for row in sdk.values() for mode in row['comparison'].values() for v in mode.values())
stress={n:read(f'{n}.json')['summary'] for n in ['bounded-sdk-stress','late-chronological-stress']};stress_pass=all(v['aggregate_passed'] for row in stress.values() for v in row.values())
q=dict(version='a-residual-v56',status='EXPERIMENTAL_NOT_PROMOTED',recommended_release='conditional-recovery-v55',local_performance_gate_passed=clean_pass and stress_pass,reason='Supplementary fresh chronological perturbations regress mean macro-F1 by 0.0000626300709885; no acceptance tolerance relaxed.',scope='Known public labels; actual inherited training and SDK serialization; deterministic local planner surrogate. Not hidden-platform validation.',platform_submitted=False,paid_model_calls=0,platform_target_met=None,platform_A_target=.61480125,chronological=fresh,sdk=sdk,stress=stress,image_verification=ver,verification=dict(native_tests=tests['native'],linux_tests=tests['linux'],image=dict(passed=ver['passed']),BC_lock=dict(passed=True),source_freeze=dict(passed=True)),performance_gates=dict(clean_chronological_and_sdk=dict(passed=clean_pass),fresh_perturbations=dict(passed=stress_pass)),limitations=['Individual perturbation regressions remain.','Two SDK rounds reuse one source/holdout partition and are not independent trials.','Fresh seeds and partitions do not make new independent datasets.','Timing is not a controlled benchmark.','The initial broad-activation residual was rejected for worst-case regressions.'])
assert not q['local_performance_gate_passed'];(O/'qualification.json').write_text(json.dumps(q,indent=2)+'\n');print(json.dumps(dict(status=q['status'],sdk=sdk,stress=stress),indent=2))
