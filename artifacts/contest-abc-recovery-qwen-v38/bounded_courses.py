"""Finite successful prerequisite chains within one unchanged time budget."""
import hashlib
import shutil
import time
import copy
import numpy as np
from recovery_policy import next_route, course_limit


def run(key, model, training, validation, plan, family, directory, seconds, *,
        execute, routes, load, measure, improves, parent_sha256, projection,
        diagnosis, round_index, plan_digest):
    from continuation_policy import regression_ranges
    from selection_rules import short_life_preserved
    started=time.monotonic();initial=measure(key,model,validation)
    original_ranges=regression_ranges(model.predict(validation['x']),validation['y']) if key=='B' else None
    current=model;digest=parent_sha256;selected=None;accepted_result=None
    experiments=[];traces=[];accepted_epoch=0;epochs=0;first_plan=copy.deepcopy(plan)
    limit=course_limit(key,family)
    for index in range(limit):
        left=seconds-(time.monotonic()-started)
        if left<15:break
        folder=directory/('experiment-'+str(index+1));folder.mkdir()
        r=execute(key,current,training,validation,plan,folder,left)
        # Retain even rejected substeps as real cost/failure evidence.
        accepted=bool(r['best_epoch'])
        if accepted:
            candidate=load(folder/'checkpoint.npz')
            candidate_metrics=measure(key,candidate,validation)
            accepted=improves(key,candidate_metrics,initial,first_plan)
            if key=='B' and 'short_life_tolerance' in plan:
                ranges=regression_ranges(candidate.predict(validation['x']),validation['y'])
                accepted=accepted and short_life_preserved(ranges,original_ranges,plan['short_life_tolerance'])
                if 'short_life_mae_tolerance' in plan:
                    a=next((x for x in ranges if x['lower']==0),None);b=next((x for x in original_ranges if x['lower']==0),None)
                    accepted=accepted and ((a is None and b is None) or
                        (a is not None and b is not None and a['mae']<=b['mae']*(1+plan['short_life_mae_tolerance'])+1e-9))
            if not accepted:
                r=dict(r,best_epoch=0,selected=r['parent'],course_parent_guard_rejected=True)
        summary={k:v for k,v in r.items() if k!='trace'}
        experiments.append(dict(round=round_index,experiment=index+1,family=family,plan_sha256=plan_digest(plan),
            parent_sha256=digest,projection=projection,diagnosis=diagnosis,training=summary,
            plan=plan,accepted=accepted))
        traces.extend(dict(row,experiment=index+1,family=family) for row in r['trace'])
        if accepted:
            selected=folder/'checkpoint.npz';accepted_result=r;accepted_epoch=epochs+r['best_epoch']
        epochs+=r['epochs']
        followup=next_route(key,family,{family:plan},r,seconds-(time.monotonic()-started),first_model=model)
        if not accepted or not followup:break
        available=routes(candidate)
        if followup not in available:break
        current=candidate;digest=hashlib.sha256(selected.read_bytes()).hexdigest()
        family=followup;plan=available[family]
    if not experiments:
        return None,[]
    total=time.monotonic()-started
    result=copy.deepcopy(experiments[0]['training'])
    result.update(parent=initial,selected=accepted_result['selected'] if accepted_result else initial,
        best_epoch=accepted_epoch,epochs=epochs,trace=traces,experiments=experiments,
        seconds=sum(x['training']['seconds'] for x in experiments),total_seconds=total,
        preparation_seconds=sum(x['training']['preparation_seconds'] for x in experiments),budget_seconds=seconds,
        search_complete=all(x['training']['search_complete'] for x in experiments),course_max_experiments=limit)
    if selected:shutil.copy2(selected,directory/'checkpoint.npz')
    return result,experiments
