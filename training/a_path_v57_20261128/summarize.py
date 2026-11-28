import json,hashlib,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'output/a_path_v57_20261128';SRC=ROOT/'artifacts/contest-abc-a-path-v57'
protocol=json.loads((OUT/'confirmation-protocol.json').read_text())
assert all(hashlib.sha256((SRC/name).read_bytes()).hexdigest()==sha for name,sha in protocol['runtime_sha256'].items())
results={}
for name,old,new in [('development','baseline-787639-recorded','candidate-787639-recorded'),
                     ('confirmation_linux','baseline-linux-797651-recorded','candidate-linux-797651-recorded')]:
    reports=[json.loads((OUT/label/'report.json').read_text()) for label in (old,new)]
    for r in reports:
        assert r['complete'] and len(r['rounds'])==10 and r['initial_sha256']==protocol['acceptance']['official_initial_sha256']
    comparison={}
    for metric in ('macro_f1','accuracy'):
        for scope in ('current','historical'):
            values=[]
            for r in reports:
                scores=[x['current_holdout'][metric] for x in r['rounds'][2:]] if scope=='current' else [x[metric] for x in r['rounds'][-1]['historical_holdouts'].values()]
                values.append(scores)
            comparison[scope+'_'+metric]=dict(baseline_mean=statistics.mean(values[0]),candidate_mean=statistics.mean(values[1]),
                baseline_worst=min(values[0]),candidate_worst=min(values[1]),regressed=sum(y<x-1e-12 for x,y in zip(*values)))
    audit=reports[1]['rounds'][-1]['method_execution']['selected']
    local_gate=all(v['candidate_mean']>=v['baseline_mean']-1e-12 and v['candidate_worst']>=v['baseline_worst']-1e-12 for v in comparison.values())
    local_gate=local_gate and audit['residual_steps']>0 and audit['residual_coef_norm']>0 and audit['public_probability_max_delta']>0
    results[name]=dict(comparison=comparison,passed=local_gate,final_method_audit=audit,
        residual_rounds=[r['round'] for r in reports[1]['rounds'] if r['residual_steps']>0],
        maximum_effective_parameters=max(r['effective_parameters'] for r in reports[1]['rounds']),
        baseline_elapsed_seconds=reports[0]['seconds'],candidate_elapsed_seconds=reports[1]['seconds'])
result=dict(status='LOCAL_FULL_PATH_VERIFIED_PLATFORM_UNVERIFIED' if all(r['passed'] for r in results.values()) else 'LOCAL_GATE_FAILED',
    scope='Full ten-round local SDK replay from official initial model. Public source partitions and simulated recorded route proposals; not private platform stream or real Qwen evidence.',
    initial_sha256=protocol['acceptance']['official_initial_sha256'],runtime_frozen=True,results=results,
    platform_metrics=None,platform_improvement_confirmed=False,formal_runs_started=0,
    limitation='Total path gain includes newly reached guard/distribution training as well as the residual branch; it is not an isolated residual causal effect.')
(OUT/'qualification.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
