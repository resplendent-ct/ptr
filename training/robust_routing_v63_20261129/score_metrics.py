"""Report explicit stage ends; never substitute training-round minima."""
from pathlib import Path
import json,hashlib
import numpy as np

ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'output/robust_routing_v63_20261129'

def gain(baseline,rmse,reference):
    gap=baseline-reference
    return (baseline-rmse)/gap if gap>1e-6 else None

def stage_score(rows,reference):
    ends=[r for r in rows if r['stage_end']]
    assert [r['round'] for r in ends]==[2,4,6,8,10]
    gains=[gain(r['original_baseline']['rmse'],r['after']['rmse'],reference) for r in ends]
    assert all(x is not None for x in gains)
    mean=float(np.mean(gains));worst=min(gains)
    return dict(mean_rmse=float(np.mean([r['after']['rmse'] for r in ends])),worst_rmse=max(r['after']['rmse'] for r in ends),
        mean_gain=mean,worst_gain=worst,performance_points=5*float(np.clip(mean,0,1))+5/3*float(np.clip(worst,0,1)),stage_gains=gains)

def historical(rows):
    records=[]
    for r in rows:
        if not r['stage_end']:continue
        for stage,v in r['historical'].items():
            records.append(dict(round=r['round'],stage=stage,anchor_rmse=v['anchor']['rmse'],rmse=v['current']['rmse'],
                relative_increase=v['current']['rmse']/v['anchor']['rmse']-1))
    return dict(scope='Historical public stage projection against first observed selected-model RMSE; diagnostic, not platform forgetting score.',
        comparisons=len(records),above_5pct=sum(r['relative_increase']>.05 for r in records),max_relative_increase=max((r['relative_increase'] for r in records),default=0),records=records)

def recovery(rows,reference):
    result=[]
    for index in range(2,6):
        stage=[r for r in rows if r['stage_index']==index]
        gains=[gain(r['original_baseline']['rmse'],r['after']['rmse'],reference) for r in stage]
        reached=next((i+1 for i,g in enumerate(gains) if g is not None and g>=.9),None)
        result.append(dict(stage=index,name=stage[0]['stage'],rounds_to_local_gain_0_9=reached,censored_after_rounds=len(stage),gains=gains))
    return dict(scope='Local proxy: rounds to 90% of restored-input reference gain, observation capped at two rounds per stage. Not official recovery points.',stages=result)

