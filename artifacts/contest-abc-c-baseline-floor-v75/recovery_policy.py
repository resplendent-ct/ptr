"""Bounded prerequisite courses and evidence from individual experiments.

A course never bypasses selection: each accepted substep continues the current
verified checkpoint and must preserve the host-parent safeguards. No round or
stage identifiers, hidden scores, or historical row identities enter scheduling.
"""
import copy


def trials(history):
    result=[]
    for row in history:
        experiments=row.get('experiments')
        result.extend(experiments if isinstance(experiments,list) and experiments else [row])
    return result


def decorate(key, model, plans):
    result=copy.deepcopy(plans)
    for name,plan in result.items():
        followup=None
        if key=='A' and name=='shape_pair' and not model.meta.get('gas_margin_heads'):
            followup='margin_features'
        elif key=='A' and name=='capacity64' and not model.meta.get('gas_pair'):
            followup='shape_pair'
        elif key=='A' and plan.get('source_gas_pairs') and not model.meta.get('a_margin_guard'):
            followup='margin_source_recovery'
        elif key=='A' and name=='margin_source_recovery' and not model.meta.get('a_source_residual'):
            followup='source_residual_recovery'
        elif key=='B':
            if name=='log_physics':
                followup='quantile_trees' if model.meta.get('residual_branch') else 'physical_residual'
            elif name=='physical_residual':followup='log_physics'
            elif name=='quantile_trees':followup='source_spectral_mix'
            elif name=='source_spectral_mix':followup='source_energy_correction'
            elif name=='source_energy_correction' and not model.meta.get('source_life_risk'):followup='source_life_risk'
            elif name=='source_life_risk':followup='risk_kernel_refine'
            elif name=='source_risk_envelope' and not model.meta.get('source_rmse_kernel'):followup='source_rmse_kernel'
            elif name=='source_rmse_kernel' and model.meta.get('source_spectral_mix',{}).get('kernel_cap',60.)<120.:followup='spectral_cap_continuation'
        elif key=='C' and name=='condition_capacity' and not model.meta.get('source_compensation'):
            # The later correction uses ordinary RMSE/MAE/NASA guards against
            # the accepted capacity checkpoint; it has no reference exception.
            followup='source_compensation'
        if followup:plan['followup_if_improved']=followup
    return result


def next_route(key, family, plans, result, remaining, *, first_model):
    """Only a declared successful structural step can unlock one followup."""
    if not result.get('best_epoch') or remaining<15:return None
    route=plans[family].get('followup_if_improved')
    return route if isinstance(route,str) else None


def course_limit(key, family):
    """Only finite architecture prerequisites can use a longer success chain.

    Ordinary refinement and calibration keep the existing two-step ceiling.
    The caller retains the same total time budget and all parent safeguards.
    """
    if key=='A' and family in ('capacity64','shape_pair'):return 3
    if key=='A' and family in ('source_gas_pairs','source_pairs_joint_early','source_pairs_isolated_early','source_pairs_continue_early'):return 3
    if key=='B' and family in ('log_physics','physical_residual','quantile_trees','source_spectral_mix','source_energy_correction'):return 8
    if key=='B' and family=='source_risk_envelope':return 3
    return 2
