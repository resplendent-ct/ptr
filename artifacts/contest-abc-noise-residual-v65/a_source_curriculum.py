"""Separate new correction mechanisms and select ramp checkpoints early.

Cases use training support and inherited branch state only. They never use
validation labels, batch identifiers, or hidden scores to fit a predictor.
"""
import copy
import numpy as np


def routes(model, training, joint_plan):
    inherited_bank = bool(model.meta.get('source_gas_pairs'))
    inherited_drift = bool(model.meta.get('gas_conditional_drift') or model.meta.get('gas_ethylene_drift'))
    supported = training is not None and len(training['y']) >= 2800 and all(
        (np.asarray(training['y']) == c).sum() >= 24 for c in range(6))
    if not inherited_bank and not supported:
        return {}
    early = dict(copy.deepcopy(joint_plan), fixed_endpoint=False, max_epochs=16,
                 min_epochs=6, patience=6, min_selection_epoch=1)
    if not supported:
        # A bank-only checkpoint may be resumed with a smaller source projection.
        # Retain it without trying to fit new all-class drift heads.
        for key in ('gas_conditional_drift', 'gas_ethylene_drift'):
            if not model.meta.get(key):
                early.pop(key, None)
        return {'source_pairs_continue_early':early}
    result = {'source_pairs_joint_early': early}
    # Omitting a branch only prevents its introduction. Never erase inherited state.
    if not inherited_drift:
        pair = copy.deepcopy(early)
        pair.pop('gas_conditional_drift', None)
        pair.pop('gas_ethylene_drift', None)
        result['source_pairs_isolated_early'] = pair
    if not inherited_bank:
        drift = copy.deepcopy(early)
        drift.pop('source_gas_pairs')
        result['conditional_drift_isolated_early'] = drift
    return result
