"""C-fit scoped sharing of exactly equal binned feature columns."""
from contextlib import contextmanager
import numpy as np


def unweighted_thresholds(column, max_bins, original, sample_weight=None):
    """Same quantiles; avoid indirect sorting and a second full unique sort."""
    if sample_weight is not None or not len(column) or not np.isfinite(column).all():
        return original(column, max_bins, sample_weight=sample_weight)
    from sklearn.ensemble._hist_gradient_boosting.common import ALMOST_INF
    ordered = np.sort(column)
    distinct = np.r_[True, ordered[1:] != ordered[:-1]]
    count = int(np.count_nonzero(distinct))
    if count == 1:
        return np.asarray([])
    if count <= max_bins:
        values = ordered[distinct].astype(np.float64)
        thresholds = np.lib.stride_tricks.sliding_window_view(values, 2).mean(axis=1)
    else:
        percentiles = np.linspace(0, 100, num=max_bins+1)[1:-1]
        thresholds = np.percentile(ordered, percentiles, method='averaged_inverted_cdf', overwrite_input=True)
    unique = np.unique(thresholds)
    if len(unique) != len(thresholds):
        thresholds = unique
    np.clip(thresholds, a_min=None, a_max=ALMOST_INF, out=thresholds)
    return thresholds


@contextmanager
def shared_histograms():
    import sklearn.ensemble._hist_gradient_boosting.grower as grower
    import sklearn.ensemble._hist_gradient_boosting.binning as binning
    original = grower.HistogramBuilder
    original_thresholds = binning._find_binning_thresholds
    cache = None

    class SharedHistogramBuilder:
        def __init__(self, x, *args, **kwargs):
            nonlocal cache
            self.impl = original(x, *args, **kwargs)
            if cache is None or cache[0] is not x:
                seen, unique, duplicates = {}, [], []
                for column in range(x.shape[1]):
                    # Full byte equality, not a probabilistic hash match.
                    content = x[:, column].tobytes()
                    if content in seen:
                        duplicates.append((column, seen[content]))
                    else:
                        seen[content] = column
                        unique.append(column)
                cache = x, np.asarray(unique, dtype=np.uint32), duplicates
            self.unique, self.duplicates = cache[1:]

        def __getattr__(self, name):
            return getattr(self.impl, name)

        def compute_histograms_brute(self, indices, allowed_features=None):
            if allowed_features is not None or not self.duplicates:
                return self.impl.compute_histograms_brute(indices, allowed_features)
            result = np.asarray(self.impl.compute_histograms_brute(indices, self.unique))
            for destination, source in self.duplicates:
                result[destination] = result[source]
            return result

        def compute_histograms_subtraction(self, parent, sibling, allowed_features=None):
            return self.impl.compute_histograms_subtraction(parent, sibling, allowed_features)

    grower.HistogramBuilder = SharedHistogramBuilder
    binning._find_binning_thresholds = lambda column, max_bins, sample_weight=None: unweighted_thresholds(column, max_bins, original_thresholds, sample_weight)
    try:
        yield
    finally:
        grower.HistogramBuilder = original
        binning._find_binning_thresholds = original_thresholds
