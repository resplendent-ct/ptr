"""Local-only routing: inherit the validated basin, then change one mechanism."""
from pathlib import Path
from harness_c_v5.router import curve_classification, fingerprint
from .storage import read_json, digest
ROOT=Path(__file__).resolve().parents[1]

def historical_evidence():
    root=ROOT/'runs/harness/c-routed-v5';old=read_json(root/'state.json')
    accepted=next(r for r in reversed(old['rounds']) if r['status']=='ACCEPTED')
    e=dict(old['route_evidence'])
    e.update(previous_state_sha256=digest(root/'state.json'),inherited_plan=accepted['plan'],
             inherited_selected=old['selected'],inherited_metrics=old['selected_metrics'],
             previous_failed_routes=[{'family':r['plan']['strategy'],'curve':curve_classification(r['before']['values']['validation/rmse_cycles'],[h['metrics']['values']['validation/rmse_cycles'] for h in r['history']]),'learning_rate':r['plan']['learning_rate'],'l2':r['plan']['l2']} for r in old['rounds'] if r['status']=='REJECTED'],
             qwen_enabled=False,model_call_ids=[],
             hypothesis='Prior failed late/clean routes reset L2 from 0.00003 to 0.0003 and changed the step schedule. Preserve the validated basin while testing distinct mechanisms; association is not causal proof.')
    return e

def next_plan(state,meta):
    from .engine import COMMON,validate
    values=state.get('selected_metrics',state['baseline_metrics'])['values']
    late=values['validation_late_le30/bias_cycles']
    biases=[values[f'validation_subset/fd00{i}/bias_cycles'] for i in range(1,5)]
    classes=[]
    if late>3:classes.append('late_overprediction')
    if max(biases)>8 and min(biases)<-8:classes.append('opposing_subset_bias')
    if state['rounds']:
        r=state['rounds'][-1]
        classes.append(curve_classification(r['before']['values']['validation/rmse_cycles'],[h['metrics']['values']['validation/rmse_cycles'] for h in r['history']])['class'])
    scores={'late_curriculum':10+20*('late_overprediction' in classes),
            'condition_balance':9+15*('opposing_subset_bias' in classes),
            'clean_multiscale':8+25*('early_peak_then_regression' in classes)}
    for d in state['router_decisions']:scores[d['family']]=-1000
    family=max(scores,key=scores.get)
    if scores[family]<0:raise ValueError('route families exhausted')
    accepted=next((r['plan'] for r in reversed(state['rounds']) if r['status']=='ACCEPTED'),state['route_evidence']['inherited_plan'])
    p=dict(COMMON,**accepted)
    p.update(strategy=family,hidden=meta['hidden'],learning_rate=meta['learning_rate'],
             lr_decay_epochs=48,lr_end_ratio=.5,augmentation_seed=808,rng_streams=1,
             min_epochs=16,patience=10,max_epochs=48,late_over_weight=0.,late_ramp_epochs=0,
             condition_balance_power=0.,balance_power=0.,mixup_alpha=0.,mixup_probability=0.)
    if family=='late_curriculum':p.update(late_over_weight=.3,late_ramp_epochs=12)
    elif family=='condition_balance':p.update(condition_balance_power=.15)
    else:p.update(noise=0.,dropout=0.,local_cycles=20.,wide_cycles=80.,wide_probability=.35)
    validate(p)
    decision={'family':family,'classification':{'classes':classes,'late_bias':late,'subset_biases':biases},
              'scores':scores,'plan':p,'training_fingerprint':fingerprint(p),
              'inherited_regularization':accepted['l2'],'actual_parent_learning_rate':meta['learning_rate'],
              'planner':'local_situation_router','qwen_enabled':False,'model_call_ids':[],
              'selection':'public-validation RMSE, with parent MAE guard and early stop; whole checkpoints restored',
              'mechanism':{'late_curriculum':'gradually introduce source-only late overprediction loss while preserving the validated low-L2 basin',
                           'condition_balance':'soft bounded source-fitted operating-condition reweighting, without validation subgroup labels in training',
                           'clean_multiscale':'remove stochastic feature perturbation and narrow same-engine lifetime difference scales'}[family]}
    return p,decision
