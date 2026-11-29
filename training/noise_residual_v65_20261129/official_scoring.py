"""Public enterprise rules supplied by the user, 2026-11-29.

Inputs are already selected stage-end metrics. Unknown references, event maps,
historical batches, costs or peer ranks must not silently become full scores.
"""
import math
from statistics import mean


def clip(x):
    return min(1., max(0., x))


def gain(key, measured, baseline, reference):
    denominator = reference-baseline if key == 'A' else baseline-reference
    if denominator <= 0:
        raise ValueError('Reference must improve on baseline; degenerate rule unspecified')
    return (measured-baseline if key == 'A' else baseline-measured)/denominator


def recovery(key, stages, drift_starts):
    """Event positions are zero-based indices of their first post-drift stage."""
    if drift_starts is None:
        return dict(points=None, events=[], reason='Frozen drift boundaries unknown')
    if not drift_starts:
        return dict(points=5., events=[])
    if list(drift_starts) != sorted(set(drift_starts)) or any(i < 1 or i >= len(stages) for i in drift_starts):
        raise ValueError('Invalid frozen drift boundaries')
    events=[]
    for n, start in enumerate(drift_starts):
        stop=drift_starts[n+1] if n+1<len(drift_starts) else len(stages)
        threshold=stages[start-1]*.9 if key=='A' else stages[start-1]/.9
        k=next((j-start+1 for j in range(start,stop) if
                (stages[j]>=threshold if key=='A' else stages[j]<=threshold)),None)
        events.append(dict(start=start,stop_exclusive=stop,pre_drift=stages[start-1],
                           threshold=threshold,k=k,points=5./k if k else 0.))
    return dict(points=mean(e['points'] for e in events),events=events)


def stability(key, batches):
    if not batches:
        return dict(points=None,batches=[],reason='No historical batch measurements supplied')
    records=[]
    for old, final in batches:
        numerator,denominator=(final,old) if key=='A' else (old,final)
        retention=1. if denominator==0 else numerator/denominator
        records.append(dict(old=old,final=final,retention=retention,points=5*clip(retention/.95)))
    return dict(points=mean(r['points'] for r in records),batches=records)


def package(key, stages, baselines, references, drift_starts, historical_batches):
    if not len(stages)==len(baselines)==len(references) or not stages:
        raise ValueError('One metric, baseline and reference per selected stage end required')
    gains=[gain(key,*r) for r in zip(stages,baselines,references)]
    return dict(raw_mean_gain=mean(gains),stage_gains=gains,
                performance=15*clip(mean(gains)),worst=5*clip(min(gains)),
                recovery=recovery(key,stages,drift_starts),stability=stability(key,historical_batches))


def resources(raw_package_gains,cpu_core_seconds,gpu_seconds,tokens,released_labels,other_team_best):
    if len(raw_package_gains)!=3:
        raise ValueError('Resource benefit requires three untruncated package means')
    if any(v<0 or not math.isfinite(v) for v in (cpu_core_seconds,gpu_seconds,tokens,released_labels)):
        raise ValueError('Invalid resource measurement')
    cost=cpu_core_seconds/3600+gpu_seconds/3600+tokens/1e6+released_labels/1000
    if cost<=0:raise ValueError('Positive cost required')
    raw=mean(raw_package_gains);benefit=0. if abs(raw)<=1e-12 else max(raw,0.)
    efficiency=benefit/cost
    if other_team_best is None:return dict(points=0. if benefit==0 else None,benefit=benefit,cost=cost,efficiency=efficiency,reason='Zero benefit' if benefit==0 else 'Frozen comparison batch unknown')
    peers=list(other_team_best);n=len(peers)+1
    rank=1+sum(p>efficiency for p in peers)+.5*sum(p==efficiency for p in peers)
    points=0. if benefit==0 else 5. if n==1 else max(1.,5-math.floor(5*(rank-1)/(n-1)))
    return dict(points=points,benefit=benefit,cost=cost,efficiency=efficiency,rank=rank,teams=n)


def total(packages,resource_points=None):
    if set(packages)!={'A','B','C'}:raise ValueError('All three packages required for total')
    components={name:mean(p[name] for p in packages.values()) for name in ('performance','worst')}
    for name in ('recovery','stability'):
        values=[p[name]['points'] for p in packages.values()]
        components[name]=mean(values) if all(v is not None for v in values) else None
    components['resources']=resource_points
    components['total']=sum(components.values()) if all(v is not None for v in components.values()) else None
    return components
