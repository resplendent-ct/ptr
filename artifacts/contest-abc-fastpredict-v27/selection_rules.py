"""Explicit candidate guards and bounded training objectives for v22."""
import numpy as np


def nasa_score(prediction, target):
    error = np.asarray(prediction) - target
    return float(np.expm1(np.where(error > 0, error / 10., -error / 13.)).sum())


def short_life_preserved(candidate, parent, tolerance=.03):
    a = next((r for r in candidate if r['lower'] == 0 and r['upper'] == 30), None)
    b = next((r for r in parent if r['lower'] == 0 and r['upper'] == 30), None)
    if a is None or b is None:
        return a is None and b is None
    return a['samples'] == b['samples'] and a['rmse'] <= b['rmse'] * (1 + tolerance) + 1e-9


def asymmetric_huber(error, weights, delta, over_weight):
    """Huber loss with a bounded derivative; no exponential training term."""
    if delta <= 0 or over_weight < 1:
        raise ValueError('Invalid asymmetric Huber configuration')
    factor = weights * np.where(error > 0, over_weight, 1.)
    magnitude = np.abs(error)
    values = np.where(magnitude <= delta, error ** 2, 2 * delta * magnitude - delta ** 2)
    return float(np.mean(factor * values)), 2 * factor * np.clip(error, -delta, delta) / len(error)
