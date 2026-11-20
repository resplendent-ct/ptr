"""Validation-led situation classification, rather than replaying historical stages."""
from .storage import read_json
from pathlib import Path
import hashlib
import json

def fingerprint(plan):
    ignored={"strategy","max_epochs","min_epochs","patience","min_delta"}
    return hashlib.sha256(json.dumps({k:v for k,v in plan.items() if k not in ignored},sort_keys=True).encode()).hexdigest()

ROOT=Path(__file__).resolve().parents[1]
BENCHMARK={'best_reported_final_rmse_minutes':201.0151426549481,
           'best_observed_validation_rmse_minutes':195.16773943121876,
           'best_observed_run':'h56wvothmotbael7850ay','best_observed_step':744,
           'best_final_run':'um4y44bbk9ygmxsuuhmdj'}
SUPPORT={
 'dynamic_range':['scpzco5fvsb8fsfof01jr','dnz8a9lunhdkt4v1lllfd'],
 'physics_representation':['B-research-01-physics-ratios'],
 'temporal_structure':['B-research-03-within-bearing-difference-loss','B-research-06-wider-physics-degradation-model'],
 'saturation':['kp8666k3ubw91lhyxvvy4','h56wvothmotbael7850ay'],
 'late_overprediction':['um4y44bbk9ygmxsuuhmdj'],
 'cross_bearing_gap':['B-round-02-noise-dropout-weight-decay','B-research-05-balanced-degradation-loss'],
 'validation_refinement':['cc90i6isak2o0avmg72gx','4jnyq64bevkbnckfpum5v'],
 'capacity':['B-research-06-wider-physics-degradation-model'],
 'auxiliary_transfer':['h56wvothmotbael7850ay']}


GUARD_KEYS=('validation/rmse_minutes','validation/mae_minutes','validation_bearing/Bearing1_4/rmse_minutes',
            'validation_bearing/Bearing1_4/mae_minutes','validation_bearing/Bearing2_4/mae_minutes')


def recommend(values,baseline):
    return all(values[k]<=baseline[k]+1e-9 for k in GUARD_KEYS)


def next_plan(state,meta):
    metrics=state.get('selected_metrics',state['baseline_metrics']);v=metrics['values']
    context={'hidden':meta['hidden'],'features':meta.get('feature_transform','none'),'auxiliary':bool(meta.get('auxiliary_stage'))}
    families=('rbf_stage_local_mixup','rbf_phase_isolated','rbf_absolute_time_pairs')
    decisions=state.get('inherited_decisions',[])+state.get('router_decisions',[])
    counts={f:sum(d['family']==f and d.get('context')==context for d in decisions) for f in families}
    scores={f:(20.-i*3 if counts[f]==0 else -1.) for i,f in enumerate(families)};family=max(scores,key=scores.get)
    accepted=[r for r in state['rounds'] if r['status']=='ACCEPTED'];previous=accepted[-1]['plan'] if accepted else state['initial_frontier_plan']
    plan={'strategy':family,'learning_rate':.001,'noise':.03,'dropout':.05,'l2':.003,'features':'raw_log_physics','hidden':meta['hidden'],
          'pair_weight':.5,'late_over_weight':0.,'late_threshold':60.,'max_epochs':100,'min_epochs':30,'patience':30,'min_delta':.02,
          'balance_power':0.,'saturation_weight':.001,'migration_seed':0,'aux_weight':.01,'consistency_weight':0.,
          'mixup_alpha':.1,'mixup_probability':.5,'pair_local_fraction':.1,'mixup_local_fraction':0.,'pair_wide_fraction':.3,'pair_wide_probability':.25,
          'tail_mixup_scale':previous.get('tail_mixup_scale',1.),'mixup_decay_epochs':0,'mixup_end_probability':0.,
          'tail_anchor_weight':previous.get('tail_anchor_weight',0.),'phase_isolated':previous.get('phase_isolated',0),
          'pair_local_minutes':previous.get('pair_local_minutes',0.),'pair_wide_minutes':previous.get('pair_wide_minutes',0.),
          'freeze_encoder':0,'distill_weight':0.,'projected_tail_weight':0.,'group_mean_weight':0.,'huber_delta':0.,'rbf_centers':8,'freeze_backbone':1,'rbf_learning_rate':.003,'rbf_l2':.001}
    if family=='rbf_stage_local_mixup':plan.update(mixup_local_fraction=.1)
    elif family=='rbf_phase_isolated':plan.update(phase_isolated=1)
    elif family=='rbf_absolute_time_pairs':plan.update(pair_local_minutes=15.,pair_wide_minutes=90.,mixup_local_fraction=.1)
    if meta.get('rbf_state'):plan['rbf_centers']=len(meta['rbf_state']['centers'])
    if fingerprint(plan)==fingerprint(previous):raise ValueError('proposed route repeats accepted update trajectory')
    changes={k:{'before':previous.get(k),'after':v} for k,v in plan.items() if k not in ('strategy','max_epochs','min_epochs','patience','min_delta') and previous.get(k)!=v}
    decision={'training_fingerprint':fingerprint(plan),'changed_training_fields':changes,'family':family,'context':context,'scores':scores,'counts_before':counts,'diagnosis':state['diagnosis'],
              'support':['v16 frozen RBF improved global/B1/B2 but unchanged refinement replayed its rejected suffix; keep accepted source gates/core and vary within-bearing life-neighborhood, phase isolation, or physical-time pairing'],
              'inherited_hyperparameters_from':'accepted frontier only; all objectives and projections use source training examples only',
              'validation_observations':{k:v[k] for k in v if k.startswith('validation')},
              'primary_criterion':'Bearing2_4 validation RMSE; guard overall RMSE/MAE, Bearing1_4 RMSE/MAE and Bearing2_4 MAE',
              'benchmark':BENCHMARK,'plan':plan}
    return plan,decision
