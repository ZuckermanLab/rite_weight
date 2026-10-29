"""Source / sink / intermediate state definitions for rate calculations."""

import numpy as np


def states_from_labels(labels_from, labels_to, source_label, sink_label,
                       n_segs=None):
    """Split transition pairs into source, sink and intermediate index sets.

    labels_from / labels_to hold one integer state label per transition pair,
    for the start and the end of the pair. Anything that is neither
    source_label nor sink_label counts as intermediate, so the three sets
    always cover every pair.

    Returns a dict with keys seg_{from,to}_{source,sink,inter}.
    """
    labels_from = np.asarray(labels_from).ravel()
    labels_to = np.asarray(labels_to).ravel()

    if len(labels_from) != len(labels_to):
        raise ValueError("labels_from (%d) and labels_to (%d) differ in length"
                         % (len(labels_from), len(labels_to)))
    if n_segs is not None and len(labels_from) != n_segs:
        raise ValueError(
            "label arrays have length %d but there are %d transition pairs; "
            "give one label per pair, ordered like trans_from_Rfeat"
            % (len(labels_from), n_segs))
    if source_label == sink_label:
        raise ValueError("source_label and sink_label must differ")

    states = {}
    for tag, labels in (("from", labels_from), ("to", labels_to)):
        is_source = labels == source_label
        is_sink = labels == sink_label
        states["seg_%s_source" % tag] = np.flatnonzero(is_source)
        states["seg_%s_sink" % tag] = np.flatnonzero(is_sink)
        states["seg_%s_inter" % tag] = np.flatnonzero(~(is_source | is_sink))

        if not is_source.any():
            raise ValueError("no '%s' pair carries source_label=%r"
                             % (tag, source_label))

        if tag == "to" and not is_sink.any():
            raise ValueError("no '%s' pair carries sink_label=%r"
                             % (tag, sink_label))
    return states


def build_reference_segments(feats, subset_indices=None, decimals=3):
    """Deduplicated segments that random clustering draws cluster centres from.

    Near-duplicates are collapsed by rounding to `decimals` as a lookup key
    only; returned coordinates are the original unrounded rows, and returned
    indices are global (into `feats`).

    `subset_indices` restricts the pool, e.g. to the intermediate region.
    """
    feats = np.asarray(feats)
    pool = (np.arange(len(feats)) if subset_indices is None
            else np.asarray(subset_indices).ravel()).astype(np.int64)

    _, unique_local = np.unique(np.round(feats[pool], decimals), axis=0,
                                return_index=True)
    return feats[pool][unique_local], pool[unique_local]
