"""Observable checkpoint state, not a route-name claim of method activation."""
import hashlib
import numpy as np


def snapshot(model, x):
    from a_margin_guard import effective_count
    state=model.meta.get('a_source_residual') or {}
    result=dict(source_bank=bool(model.meta.get('source_gas_pairs')),
        frozen_reference=bool(model.meta.get('a_margin_guard')),
        distribution=bool(model.meta.get('a_source_distribution')),
        residual_present=bool(state),residual_steps=int(state.get('steps',0)),
        effective_parameters=effective_count(model))
    if state:
        coef=model.params['ars_coef']
        with_head=model.predict(x);without_head=model._predict_without_source_residual(x)
        result.update(residual_coef_sha256=hashlib.sha256(coef.tobytes()).hexdigest(),
            residual_coef_norm=float(np.linalg.norm(coef)),
            allowed_cells=int(np.count_nonzero(model.params['ars_allowed'])),
            public_validation_rows=len(x),
            public_probability_max_delta=float(np.max(np.abs(with_head-without_head))),
            public_decisions_changed=int(np.count_nonzero(with_head.argmax(1)!=without_head.argmax(1))))
    return result
