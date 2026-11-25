"""Explicit local scoring proxies; no official score inference.

The screenshot gives clipping AFTER averaging G, not mean of clipped G.
Nonpositive reference gaps are unavailable, not silently given zero/full marks.
"""
import math

def gain(value,baseline,reference,higher):
 gap=(reference-baseline) if higher else (baseline-reference)
 if not all(math.isfinite(v) for v in (value,baseline,reference)) or gap<=1e-8:return None
 return ((value-baseline) if higher else (baseline-value))/gap

def aggregate(values):
 finite=[v for v in values if v is not None]
 if not finite:return dict(coverage=0,total=len(values),mean=None,worst=None,mean_clipped=None,worst_clipped=None)
 mean=sum(finite)/len(finite);worst=min(finite)
 return dict(coverage=len(finite),total=len(values),mean=mean,worst=worst,mean_clipped=max(0,min(1,mean)),worst_clipped=max(0,min(1,worst)))

def retention(value,anchor,higher):
 # Regression uses reciprocal-error quality; definition is explicitly provisional.
 if higher:return value/anchor if anchor>0 else None
 return anchor/value if value>0 else (1. if anchor==0 else float('inf'))

def recoveries(rows,metric,higher):
 episodes=[];current=None
 for row in rows:
  stage=row['stage']
  if stage=='clean':
   current=None;continue
  if current is None or current['stage']!=stage:
   current=dict(stage=stage,start_round=row['round'],rounds_observed=0,recovered_after_rounds=None,already_recovered_before_training=False,legacy_103_after_rounds=None)
   episodes.append(current)
  current['rounds_observed']+=1;reference=row['proxy_reference'][metric]
  if current['rounds_observed']==1 and retention(row['before'][metric],reference,higher)>=.9:
   current['already_recovered_before_training']=True;current['recovered_after_rounds']=0
  if current['recovered_after_rounds'] is None and retention(row['after'][metric],reference,higher)>=.9:current['recovered_after_rounds']=current['rounds_observed']
  legacy=(row['after'][metric]>=reference-.01) if higher else (row['after'][metric]<=reference*1.03)
  if legacy and current['legacy_103_after_rounds'] is None:current['legacy_103_after_rounds']=current['rounds_observed']
 for e in episodes:e['censored']=e['recovered_after_rounds'] is None
 return episodes

def summarize(report):
 rows=report['rounds'];metric=report['metric'];higher=report['key']=='A';g=[gain(x['after'][metric],x['static'][metric],x['proxy_reference'][metric],higher) for x in rows]
 losses=[x['after'][metric] for x in rows];historical=[]
 for x in rows:
  for stage,record in x['historical'].items():
   kept=retention(record['current'][metric],record['anchor'][metric],higher)
   allowed=(kept is not None and kept>=.95) if higher else record['current'][metric]<=record['anchor'][metric]*1.05+1e-12
   historical.append(dict(round=x['round'],stage=stage,retention=kept,anchor=record['anchor'][metric],current=record['current'][metric],within_five_percent=allowed))
 result=dict(metric=metric,raw_mean=sum(losses)/len(losses),raw_worst=(min if higher else max)(losses),mature_counterfactual_gain=aggregate(g),recovery_proxy=recoveries(rows,metric,higher),historical=historical,historical_min_retention=min((x['retention'] for x in historical if x['retention'] is not None),default=None),historical_all_within_five_percent=all(x['within_five_percent'] for x in historical),epochs=sum((x['training'] or {}).get('epochs',0) for x in rows),training_wall_seconds=sum(x['training_wall_seconds'] for x in rows),training_process_cpu_seconds=sum(x['training_process_cpu_seconds'] for x in rows))
 if all('provided_initial_static' in x for x in rows):result['provided_initial_gain']=aggregate([gain(x['after'][metric],x['provided_initial_static'][metric],x['proxy_reference'][metric],higher) for x in rows])
 return result
