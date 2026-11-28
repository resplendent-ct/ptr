"""Refit only the existing B residual coefficients using current source rows.

The residual target accounts for the inherited risk correction. Centers,
scalers, classifiers, architecture, and optimizer state are preserved. Validation
does not enter the solve. Promotion remains subject to the usual B guards.
"""
import copy
import numpy as np


def fit_epoch(model, x, y, damping=.25):
    if not 0 < damping <= 1 or model.meta.get('input_alignment'):
        raise ValueError('Risk refinement requires an unaligned inherited model')
    state = model.meta.get('source_life_risk')
    if not state or state['steps'] <= 0:
        raise ValueError('Risk refinement requires a active inherited risk branch')
    if len(x) != len(y) or len(y) < 512:
        raise ValueError('Risk refinement requires sufficient source rows')
    z = np.clip((np.log(np.maximum(abs(x[:, state['indices']]), 1e-10))
                 - state['mean']) / state['scale'], -10, 10)
    centers = model.params['risk_centers']
    norms = (centers * centers).sum(1)
    distance = np.maximum(0., (z * z).sum(1)[:, None] + norms[None, :] - 2 * z @ centers.T)
    phi = np.exp(-distance / state['bandwidth'])
    center_distance = np.maximum(0., norms[:, None] + norms[None, :] - 2 * centers @ centers.T)
    kernel = np.exp(-center_distance / state['bandwidth'])
    reference = copy.copy(model)
    reference.meta = dict(model.meta, source_life_risk=dict(state, kernel_strength=0.))
    target = (y - reference.predict(x) - state['target_mean']) / state['target_scale']
    optimum = np.linalg.solve(phi.T @ phi + .1 * kernel + np.eye(len(centers)) * 1e-6,
                              phi.T @ target)
    if not np.isfinite(optimum).all():
        raise ValueError('Nonfinite source residual optimum')
    model.params['risk_kernel'] += damping * (optimum - model.params['risk_kernel'])
