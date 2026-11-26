import json,hashlib,zipfile
from pathlib import Path
import sys,numpy as np
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'output/source_envelope_v42_20261126';SRC=ROOT/'artifacts/contest-abc-source-envelope-v42';sys.path[:0]=[str(SRC),str(SRC/'official-sdk')]
import contest_submission as app
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();read=lambda p:json.loads(p.read_text())
freeze=read(OUT/'confirmation-freeze.json');assert all(sha(SRC/n)==h for n,h in freeze['source'].items())
origin=read(ROOT/'output/report_optimization_v39_20261126/replay-report-recovery-v39-B-final/report.json');base=app.backend('B').load(ROOT/origin['rounds'][-1]['selected_checkpoint'])
with (ROOT/'cpu-b-rul-20261110-v1/public/validation.jsonl').open() as f:clean=app.rows_data((json.loads(s) for s in f),base)
clean_prediction=base.predict(clean['x']);checked=set();limits=[];evidence=OUT/'delivery-evidence';evidence.mkdir(exist_ok=True)
def summarize(name,verify=False):
 p=OUT/name/'report.json';r=read(p);rows=r['rounds'];values=[x['after']['mae'] for x in rows];threshold=rows[0]['proxy_reference']['mae']/.9;episodes=[];current=None
 if verify:
  source_model=app.backend('B').load(ROOT/rows[0]['checkpoint']);source_prediction=source_model.predict(clean['x']);source_score=app.measure('B',source_model,clean);base_score=app.measure('B',base,clean)
  assert all(source_score[k]<=base_score[k]+1e-9 for k in ('mae','rmse'))
 for x in rows:
  if x['stage']=='clean':current=None
  else:
   if current is None or current['stage']!=x['stage']:
    current=dict(stage=x['stage'],start=x['round'],updates=0,recovered_after=0 if x['before']['mae']<=threshold else None);episodes.append(current)
   current['updates']+=1
   if current['recovered_after'] is None and x['after']['mae']<=threshold:current['recovered_after']=current['updates']
  if verify:
   assert all(x['short_life']['after'][k]<=x['short_life']['before'][k]*1.03+1e-8 for k in ('mae','rmse'))
   assert all(a['current']['mae']<=a['anchor']['mae']*1.05+1e-8 for a in x['historical'].values())
   cp=ROOT/x['checkpoint']
   if str(cp) not in checked:
    m=app.backend('B').load(cp);np.testing.assert_array_equal(m.predict(clean['x']),source_prediction);s=m.meta.get('input_alignment') or {}
    count=sum(v.size for v in m.params.values())+sum(np.asarray(v).size for v in s.get('identity_model',{}).get('params',{}).values())+sum(np.asarray(v).size for e in s.get('memories',[]) for v in e['model']['params'].values())
    if m.meta.get('source_risk_envelope'):
     e=m.meta['source_risk_envelope'];count+=len(e['geometry']['nodes'])+30
    with zipfile.ZipFile(cp) as z:expanded=sum(i.file_size for i in z.infolist())
    assert count<=100000 and cp.stat().st_size<=16*1024*1024 and expanded<=16*1024*1024
    limits.append(dict(checkpoint=str(cp.relative_to(ROOT)),parameters=count,bytes=cp.stat().st_size,expanded_bytes=expanded,memories=len(s.get('memories',[]))))
    checked.add(str(cp))
    state=s;live={}
    if state:app.backend('B').load(cp).validate()
 out=dict(mean_mae=sum(values)/len(values),worst_mae=max(values),final_mae=values[-1],rounds=len(rows),
          recovered_episodes=sum(x['recovered_after'] is not None for x in episodes),total_episodes=len(episodes),episodes=episodes,
          recovery_error_threshold=threshold,process_cpu_seconds=sum(x['training_process_cpu_seconds'] for x in rows),
          training_epochs=sum((x['training'] or {}).get('epochs',0) for x in rows),path=str(p.relative_to(ROOT)),sha256=sha(p))
 compact=[]
 for x in rows:
  row={k:v for k,v in x.items() if k not in ('training','experiments')};row['training']={k:v for k,v in (x['training'] or {}).items() if k in ('parent','selected','epochs','best_epoch','risk_preservation_search','calibration_backtracking','total_seconds')};compact.append(row)
 (evidence/(name+'.json')).write_text(json.dumps(dict(scope=r['scope'],source=out['path'],source_sha256=out['sha256'],rounds=compact),indent=2)+'\n')
 return out
pairs=[]
for scenario in ('confirm1','confirm2'):
 for flow in ('abrupt','gradual','recurring'):
  old=summarize('average-recovery-v41-B-'+scenario+'-'+flow+'-final');new=summarize('source-envelope-v42-B-'+scenario+'-'+flow+'-final',True)
  assert new['rounds']==old['rounds'] and new['mean_mae']<=old['mean_mae']+1e-8 and new['worst_mae']<=old['worst_mae']+1e-8
  assert new['recovered_episodes']>=old['recovered_episodes']
  pairs.append(dict(scenario=scenario,flow=flow,baseline=old,candidate=new))
s=dict(status='local_confirmation_complete_not_submitted',baseline='v41',candidate='v42',confirmation=pairs,
 confirmation_rounds=sum(p['baseline']['rounds']+p['candidate']['rounds'] for p in pairs),runtime_unchanged_after_confirmation=True,
 guard_checks=dict(short_life_three_percent=True,historical_five_percent=True,improved_clean_bitwise_retained=True,checkpoints=len(checked),max_parameters=max(x['parameters'] for x in limits),max_checkpoint_bytes=max(x['bytes'] for x in limits),max_expanded_bytes=max(x['expanded_bytes'] for x in limits)),actual_model_calls=0,platform_submissions=0)
for k in ('baseline','candidate'):
 s[k+'_aggregate']=dict(mean_mae=sum(p[k]['mean_mae']*p[k]['rounds'] for p in pairs)/sum(p[k]['rounds'] for p in pairs),worst_mae=max(p[k]['worst_mae'] for p in pairs),recovered=sum(p[k]['recovered_episodes'] for p in pairs),total_episodes=sum(p[k]['total_episodes'] for p in pairs),process_cpu_seconds=sum(p[k]['process_cpu_seconds'] for p in pairs))
s['average_error_reduction_percent']=100*(1-s['candidate_aggregate']['mean_mae']/s['baseline_aggregate']['mean_mae'])
(OUT/'summary.json').write_text(json.dumps(s,ensure_ascii=False,indent=2)+'\n');(OUT/'guard-verification.json').write_text(json.dumps(dict(passed=True,limits=limits,**s['guard_checks']),indent=2)+'\n')
print(json.dumps({k:v for k,v in s.items() if k!='confirmation'},indent=2))
