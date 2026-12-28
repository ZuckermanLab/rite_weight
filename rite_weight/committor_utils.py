"""Committor from equilibrium and rate weights.

    q_source(i) = [w_rate(i) / w_rate(source)] / [w_eq(i) / w_eq(source)]

w(i) is the summed weight of all segments starting in cluster i. Requires
detailed balance and a rate run started from the equilibrium weights.
"""

import warnings

import numpy as np


def _normalize(weights_eq, weights_rate, labels_from, source_label, sink_label):
    """Scale both weight sets to 1 in the source."""
    w_eq = np.asarray(weights_eq, dtype=np.float64)
    w_rate = np.asarray(weights_rate, dtype=np.float64)
    labels = np.asarray(labels_from)

    if not w_eq.shape == w_rate.shape == labels.shape:
        raise ValueError("weights and labels must have one entry per segment")
    if not (np.isfinite(w_eq).all() and np.isfinite(w_rate).all()):
        raise ValueError("weights must be finite")
    if source_label == sink_label:
        raise ValueError("source_label and sink_label must differ")

    source = labels == source_label
    sink = labels == sink_label
    if not source.any() or not sink.any():
        raise ValueError("source_label or sink_label not found in labels_from")

    w_eq = w_eq / w_eq[source].sum()
    w_rate = w_rate / w_rate[source].sum()
    if np.abs(w_eq[source] - w_rate[source]).sum() > 2e-3:
        warnings.warn("source weights differ between the two runs; start the "
                      "rate run from weights_eq", stacklevel=3)
    return w_eq, w_rate, source, sink


def committor_from_weights(weights_eq, weights_rate, labels_from,
                           source_label, sink_label, cluster_ids,
                           n_clusters=None):
    """Committor per cluster, averaged over the equilibrium distribution.

    labels_from and cluster_ids hold the state label and the integer cluster
    of each segment's start point. Negative cluster_ids are ignored.
    Returns a dict with q_source, q_sink, p_eq, p_rate and n_segs. Only
    intermediate segments are counted; empty clusters are NaN.
    """
    w_eq, w_rate, source, sink = _normalize(
        weights_eq, weights_rate, labels_from, source_label, sink_label)

    ids = np.asarray(cluster_ids)
    if ids.shape != w_eq.shape or not np.issubdtype(ids.dtype, np.integer):
        raise ValueError("cluster_ids must be one integer per segment")
    if n_clusters is None:
        n_clusters = ids.max() + 1
    elif ids.max() >= n_clusters:
        raise ValueError("cluster_ids must be smaller than n_clusters")

    use = ~source & ~sink & (ids >= 0)
    p_eq = np.bincount(ids[use], w_eq[use], minlength=n_clusters)
    p_rate = np.bincount(ids[use], w_rate[use], minlength=n_clusters)
    n_segs = np.bincount(ids[use], minlength=n_clusters)
    with np.errstate(divide='ignore', invalid='ignore'):
        q_source = np.where(p_eq > 0, p_rate / p_eq, np.nan)

    return {'q_source': q_source, 'q_sink': 1 - q_source,
            'p_eq': p_eq, 'p_rate': p_rate, 'n_segs': n_segs}


def committor_per_segment(weights_eq, weights_rate, labels_from,
                          source_label, sink_label):
    """Committor to the source at the start point of every segment."""
    w_eq, w_rate, source, sink = _normalize(
        weights_eq, weights_rate, labels_from, source_label, sink_label)
    with np.errstate(divide='ignore', invalid='ignore'):
        q_source = np.where(w_eq > 0, w_rate / w_eq, np.nan)
    q_source[source] = 1
    q_source[sink] = 0
    return q_source
