"""Summarize all actual-SDK quality and resource comparisons without promotion."""
import json, sys, hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'output/c_speed_v49_20261127'
BASE = ROOT/'output/robust_native_v47_20261127'

def report(name):
    return json.loads((BASE/name/'report.json').read_text())

def summary(r):
    rows = r['rounds']
    return dict(first_wall_seconds=rows[0]['training_wall_seconds'],
                first_cpu_seconds=rows[0]['training_process_cpu_seconds'],
                total_wall_seconds=sum(x['training_wall_seconds'] for x in rows),
                total_cpu_seconds=sum(x['training_process_cpu_seconds'] for x in rows),
                peak_rss_bytes=max(x['harness_peak_rss_bytes'] for x in rows),
                candidate_bytes=sum(x['upload_bytes']['candidate'] for x in rows),
                state_bytes=sum(x['upload_bytes']['state'] for x in rows),
                calls=sum(x['model_calls'] for x in rows),
                context_bytes=sum(x['context_bytes'] for x in rows),
                max_parameters=max(x['effective_parameters'] for x in rows),
                max_checkpoint_bytes=max(x['checkpoint_bytes'] for x in rows))

v38=report(sys.argv[2] if len(sys.argv)>2 else 'sdk-recovery-qwen-v38-C-final-paired')
v47=report('sdk-robust-native-v47-C-versus47')
candidate=report(sys.argv[1] if len(sys.argv)>1 else 'sdk-c-speed-v49-C-runtime5')
result=dict(scope='Local actual SDK with deterministic planner surrogate; no platform or paid calls.',v38=summary(v38),v47=summary(v47),candidate=summary(candidate),rounds=[])
for old,new in zip(v47['rounds'],candidate['rounds']):
    comparisons={}
    for field in ('after','clean_anchor','shortlife'):
        comparisons[field]={k:new[field][k]<=value for k,value in old[field].items() if isinstance(value,(float,int))}
    comparisons['historical']={stage:{k:new['historical'][stage]['current'][k]<=value for k,value in data['current'].items() if isinstance(value,(float,int))} for stage,data in old['historical'].items()}
    result['rounds'].append(dict(round=new['round'],metrics=comparisons,refinement=(new['training'] or {}).get('source_refinement')))
result['speed']={k:result['candidate'][k]<=result['v38'][k] for k in ('first_wall_seconds','first_cpu_seconds','total_wall_seconds','total_cpu_seconds')}
if len(sys.argv)>1 and '-linux' in sys.argv[1]:
    result['speed']={}
    result['speed_comparison_scope']='Not compared: candidate Linux/amd64 emulation versus native macOS reference.'
result['resources']={k:result['candidate'][k]<=result['v47'][k] for k in ('peak_rss_bytes','candidate_bytes','state_bytes','calls','context_bytes','max_parameters','max_checkpoint_bytes')}
def all_true(x):
    return all(all_true(v) for v in x.values()) if isinstance(x,dict) else x is True
result['all_round_metrics_pass']=all(all_true(r['metrics']) for r in result['rounds'])
result['complete_rounds']=len(candidate['rounds'])==10
result['status']='PENDING_INDEPENDENT_AND_LINUX_CHECKS'
tag=sys.argv[1] if len(sys.argv)>1 else 'sdk-c-speed-v49-C-runtime5'
(OUT/(tag+'-audit.json')).write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k!='rounds'},indent=2))
