import sys
import time

import numpy as np
import h5py
from sklearn.neighbors import NearestNeighbors
from rite_weight.clustering_utils import RandomClustering
import rite_weight.transition_matrix_utils as tm
from rite_weight.reweighting_utils import reweights_calculate
from rite_weight.clustering_utils import SourceSinkRandomClustering
import rite_weight.state_utils as su


def _format_duration(seconds):
    """'5s' / '3m07s' / '1h02m', or '?' if not finite (e.g. before the first
    iteration completes, when a rate estimate divides by zero elapsed time)."""
    if not np.isfinite(seconds):
        return "?"
    seconds = max(0, int(round(seconds)))
    m, s = divmod(seconds, 60)
    h, m = divmod(m, 60)
    if h:
        return "%dh%02dm" % (h, m)
    if m:
        return "%dm%02ds" % (m, s)
    return "%ds" % s


def _in_notebook():
    """True inside a Jupyter/JupyterLab notebook kernel.

    A notebook's stdout is piped to the frontend over ZMQ rather than being a
    real terminal, so sys.stdout.isatty() is False there even though the
    output cell renders \\r carriage returns as an in-place update just like
    a terminal does. IPython running directly in a terminal (as opposed to a
    notebook) already has isatty() True, so this only needs to catch the
    notebook/JupyterLab case specifically (ZMQInteractiveShell), not IPython
    in general.
    """
    try:
        from IPython import get_ipython
        shell = get_ipython()
    except ImportError:
        return False
    return shell is not None and shell.__class__.__name__ == 'ZMQInteractiveShell'


def _supports_inplace_progress():
    """True where overwriting a line with \\r actually updates in place:
    a live terminal, or a Jupyter/JupyterLab notebook cell. False for
    anything else stdout might be redirected to (a SLURM/PBS log file, a
    pipe, ...), where \\r would just litter the file with control characters
    instead of updating anything."""
    return sys.stdout.isatty() or _in_notebook()


class rite_weight_model:
    def __init__(self, config, knn_k=10):
        self.trans_from_feat = np.load(config['trans_from_Rfeat_path'])
        self.trans_to_feat = np.load(config['trans_to_Rfeat_path'])

        # Dedup key is rounded, but stored coords are the original rows,
        # so each cluster centre is a real segment.
        self.ref_segs_feat, self.ref_segs_indices = su.build_reference_segments(
            self.trans_from_feat, decimals=self.ROUND_DECIMALS)

        # kNN graphs are built lazily (needed only if smoothing_factor_nn >
        # 0), cached after the first call. _ensure_knn() covers all segments
        # (equilibrium); _ensure_knn_inter() is intermediate-only (rate).
        self.knn_k = knn_k
        self.nn = None
        self.knn_indices = None
        self.nn_inter = None
        self.knn_indices_inter = None
        self._knn_inter_region = None

        # No-op unless the config has a source/sink state definition.
        self._init_state_definition(config)

    # Rounding used only as the dedup key for reference segments; stored
    # coordinates stay unrounded.
    ROUND_DECIMALS = 3

    def _ensure_knn(self):
        """Fit the kNN graph and cache neighbour indices, at most once.

        Identical result to building it eagerly in __init__; a run with
        smoothing_factor_nn = 0 simply never triggers it.
        """
        if self.knn_indices is not None:
            return
        self.nn = NearestNeighbors(n_neighbors=self.knn_k + 1, metric="euclidean")
        self.nn.fit(self.trans_from_feat)

        # Drop the first column: a point's nearest neighbor is itself.
        distances, indices = self.nn.kneighbors(self.trans_from_feat)
        self.knn_indices = indices[:, 1:]

    def _ensure_knn_inter(self, restrict_to):
        """Like _ensure_knn, but fit only on `restrict_to`.

        So intermediate-only smoothing never uses a source or sink segment as
        a neighbor. Indices are global (into trans_from_feat) despite the
        graph being fit on the given subset. Cached; rebuilt if `restrict_to`
        differs from what the cache was built with.
        """
        restrict_to = np.asarray(restrict_to)
        if (self.knn_indices_inter is not None
                and self._knn_inter_region is not None
                and np.array_equal(self._knn_inter_region, restrict_to)):
            return
        feat_sub = self.trans_from_feat[restrict_to]
        self.nn_inter = NearestNeighbors(n_neighbors=self.knn_k + 1, metric="euclidean")
        self.nn_inter.fit(feat_sub)

        _, local_indices = self.nn_inter.kneighbors(feat_sub)
        self.knn_indices_inter = restrict_to[local_indices[:, 1:]]
        self._knn_inter_region = restrict_to

    def _init_state_definition(self, config):
        """Load the source/sink state definition, if the config carries one.

        Needs four keys; without them the model stays in equilibrium mode:
            trans_from_state_path, trans_to_state_path
                .npy integer state labels, one per transition pair, ordered
                like trans_from_Rfeat / trans_to_Rfeat.
            source_label, sink_label
                which labels mark the source and the sink.
        """
        self.has_state_definition = False
        self.states = None
        self.ref_segs_feat_rate = None
        self.ref_segs_indices_rate = None

        keys = ('trans_from_state_path', 'trans_to_state_path',
                'source_label', 'sink_label')
        present = [k for k in keys if k in config]
        if not present:
            if any(k.startswith('seg_') and k.endswith('_path') for k in config):
                raise ValueError(
                    "index-array state definitions are no longer supported; "
                    "give per-pair state labels via %s" % ", ".join(keys))
            return
        if len(present) < len(keys):
            raise ValueError("a state definition needs all of %s (missing %s)"
                             % (", ".join(keys),
                                ", ".join(k for k in keys if k not in config)))

        self.states = su.states_from_labels(
            np.load(config['trans_from_state_path']),
            np.load(config['trans_to_state_path']),
            config['source_label'], config['sink_label'],
            n_segs=len(self.trans_from_feat))

        # Reference set is intermediate-only too, matching the clustering.
        self.ref_segs_feat_rate, self.ref_segs_indices_rate = \
            su.build_reference_segments(self.trans_from_feat,
                                        self.states['seg_from_inter'],
                                        self.ROUND_DECIMALS)
        self.has_state_definition = True

    def rite_weight_iter(self, weights_started=None, clusters=None, total_iterations=None,
                         weightout_fq=None, output_file='Reweights',
                         learning_rate=1, smoothing_factor=0.01,
                         smoothing_factor_nn=0.00, seed=42, save_last=100,
                         max_resample_attempts=100, verbose=True):
        """Randomized iterative reweighting toward the equilibrium steady state.

        Each iteration draws random cluster centres, builds a transition
        matrix from the current weights, solves for its stationary
        distribution, and rescales the weights to match it. Averaging over
        many random discretizations removes the dependence on any one.
        Saves weights every weightout_fq iterations to <output_file>.h5, and
        the mean of the last save_last saves to <output_file>_avg_last.npy.
        """
        if clusters is None or total_iterations is None or weightout_fq is None:
            raise TypeError("rite_weight_iter requires clusters, "
                            "total_iterations and weightout_fq")

        total_segs = len(self.trans_from_feat)
        if weights_started is None:
            weights_started = np.full(total_segs, 1.0 / total_segs)

        self.total_clusters = clusters
        self.clusterer = RandomClustering(self.trans_from_feat,
                                          self.trans_to_feat,
                                          self.total_clusters, seed)
        # Saves happen at iteration 0 and every weightout_fq after; that's
        # ceil(total_iterations / weightout_fq) saves, not the floor.
        n_saves = (total_iterations + weightout_fq - 1) // weightout_fq

        # Context manager: closes/flushes the file even if the loop raises.
        with h5py.File(output_file + ".h5", "w") as h5file:
            weights_history = h5file.create_dataset(
                "weights_history",
                shape=(n_saves, total_segs),
                dtype=np.float32,
                chunks=(1, total_segs),
                compression="gzip")

            h5file.attrs["clusters"] = clusters
            h5file.attrs["total_iterations"] = total_iterations
            h5file.attrs["learning_rate"] = learning_rate
            h5file.attrs["seed"] = seed
            h5file.attrs["weightout_fq"] = weightout_fq
            h5file.attrs["smoothing_factor"] = smoothing_factor
            h5file.attrs["smoothing_factor_nn"] = smoothing_factor_nn

            weights_in = weights_started
            last_save_idx = -1
            start_time = time.time()
            self._last_progress_len = 0

            for reweight_iteration in range(total_iterations):
                pSS, trans_index_pair, reason = self._solve_steady_state(
                    weights_in, self.ref_segs_feat, max_resample_attempts)
                if pSS is None:
                    if verbose:
                        self._finish_progress()
                    self._report_failure(reweight_iteration, reason,
                                         max_resample_attempts, smoothing_factor,
                                         smoothing_factor_nn)
                    break

                weights_in = reweights_calculate(weights_in, trans_index_pair, pSS,
                                                 learning_rate, smoothing_factor)
                weights_in = self.smooth_weights_knn(weights_in, smoothing_factor_nn)

                if reweight_iteration % weightout_fq == 0:
                    last_save_idx = reweight_iteration // weightout_fq
                    weights_history[last_save_idx, :] = weights_in.astype(np.float32)
                    if last_save_idx % 10 == 0:
                        h5file.flush()
                    if verbose:
                        self._report_progress(reweight_iteration, total_iterations,
                                              start_time)
            else:
                if verbose and total_iterations > 0:
                    # Final line always shows true completion, even if
                    # the last save fell short of the true last iteration.
                    self._report_progress(total_iterations - 1,
                                          total_iterations, start_time)
                if verbose:
                    self._finish_progress()

            h5file.flush()
            if last_save_idx >= 0:
                self._save_average(weights_history, last_save_idx, save_last,
                                   output_file)

    # -- shared by both loops --------------------------------------------
    def _solve_steady_state(self, weights, ref_segs_feat, max_attempts,
                            source_sink=False):
        """Draw cluster centres until they give a usable steady state.

        Returns (pSS, trans_index_pair, reason). `reason` is None on success,
        otherwise a short tag naming why every attempt failed, which
        _report_failure turns into advice.
        """
        n_nan = n_negative = 0
        for _ in range(max_attempts):
            if source_sink:
                pairs = self.clusterer.get_random_clusters_cdist_sourcesink(
                    ref_segs_feat)
            else:
                pairs = self.clusterer.get_random_clusters_cdist(ref_segs_feat)
            Tmatrix = tm.get_Tmatrix(weights, pairs)

            if not tm.is_valid_tmatrix(Tmatrix):
                n_nan += 1
                continue
            pSS = tm.get_steady_state_checked(Tmatrix)
            if pSS is None:
                n_nan += 1
            elif np.min(pSS) <= 0:
                n_negative += 1
            else:
                return pSS, pairs, None

        return None, None, ('nan' if n_nan >= n_negative else 'negative')

    def _report_progress(self, iteration, total_iterations, start_time, extra=None):
        """Print a progress update: percent complete, elapsed/ETA, and any
        extra text (e.g. the running flux/MFPT estimate in rate mode).

        Updates in place (\\r) on a live terminal or in a Jupyter notebook
        cell; prints one line per call when stdout is redirected elsewhere
        (e.g. a SLURM/PBS log file), since overwriting a line makes no sense
        once there's nowhere to overwrite it in place. Padded with trailing
        spaces to the previous line's length, so a shorter line (e.g. eta
        dropping from "3m07s" to "0s") doesn't leave old characters behind.
        """
        frac = (iteration + 1) / total_iterations
        elapsed = time.time() - start_time
        eta = elapsed * (1.0 - frac) / frac if frac > 0 else float('nan')
        msg = ("%3.0f%%  %d/%d iters  elapsed %s  eta %s"
              % (100 * frac, iteration + 1, total_iterations,
                 _format_duration(elapsed), _format_duration(eta)))
        if extra:
            msg += "  " + extra
        if _supports_inplace_progress():
            pad = max(0, self._last_progress_len - len(msg))
            self._last_progress_len = len(msg) + pad  # widest line printed so far
            print("\r" + msg + " " * pad, end="", flush=True)
        else:
            print(msg, flush=True)

    @staticmethod
    def _finish_progress():
        """Move off the in-place progress line before printing anything else."""
        if _supports_inplace_progress():
            print()

    def _report_failure(self, iteration, reason, max_attempts,
                        smoothing_factor, smoothing_factor_nn):
        """Explain a failed solve and suggest what to change."""
        print("iteration %d: no valid steady state after %d attempts - "
              "stopping." % (iteration, max_attempts))

        if reason == 'nan':
            print("  Cause: the transition matrix kept coming out with empty "
                  "rows (a cluster that receives transitions but emits none), "
                  "which makes the steady-state solve impossible.")
            if smoothing_factor <= 0:
                print("  Most likely fix: smoothing_factor is %g. With no "
                      "smoothing, segment weights can fall arbitrarily close "
                      "to zero and leave clusters with no outgoing flux. Try "
                      "smoothing_factor=0.01." % smoothing_factor)
                if smoothing_factor_nn <= 0:
                    print("  smoothing_factor_nn is also 0; a small value "
                          "there (e.g. 0.01) spreads weight between "
                          "neighbouring segments as well.")
            else:
                print("  smoothing_factor is %g, so weights should be bounded "
                      "away from zero. This more likely means too many "
                      "clusters for the data: some Voronoi cells are ending "
                      "up empty. Try fewer clusters, or raise "
                      "max_resample_attempts." % smoothing_factor)
        else:
            print("  Cause: the steady-state solve kept returning negative "
                  "probabilities, i.e. it did not converge on this "
                  "discretization.")
            print("  Try fewer clusters, or raise max_resample_attempts "
                  "(currently %d)." % max_attempts)

    @staticmethod
    def _save_average(weights_history, last_save_idx, save_last, output_file):
        """Mean of the last save_last saved iterations."""
        num_saved = last_save_idx + 1
        start = num_saved - min(save_last, num_saved)
        avg = weights_history[start:num_saved].mean(axis=0).astype(np.float32)
        np.save(output_file + "_avg_last.npy", avg)
        return avg

    def smooth_weights_knn(self, weights, smoothing_factor_nn=0.01):
        if smoothing_factor_nn <= 0:
            return weights

        self._ensure_knn()
        neighbor_avg = np.mean(weights[self.knn_indices], axis=1)
        smoothed = (1.0 - smoothing_factor_nn) * weights + smoothing_factor_nn * neighbor_avg

        # clip numerical noise below 0, then renormalize
        smoothed = np.clip(smoothed, 0.0, None)
        total = smoothed.sum()
        smoothed /= total
        return smoothed

    # -- rate / non-equilibrium extension --------------------------------
    def rite_weight_rate_iter(self, weights_started=None, clusters=None, total_iterations=None,
                              weightout_fq=None, output_file='Reweights_rate',
                              learning_rate=1, smoothing_factor=0.01,
                              smoothing_factor_nn=0.00, seed=42, save_last=100,
                              lag_time=1.0,
                              max_resample_attempts=100,
                              smooth_macrostates=False, verbose=True):
        """Reweight under a source -> sink boundary condition, recording the rate.

        Same scheme as rite_weight_iter, but only the intermediate region is
        clustered, source and sink enter as two coarse states, and a
        recycling boundary condition (sink -> source) makes the stationary
        distribution a non-equilibrium steady state. Flux into the sink is
        recorded every weightout_fq iterations: MFPT = lag_time / flux -
        lag_time (the recycling step is not counted), rate = 1 / MFPT.
        Needs a state definition in the config (see _init_state_definition).
        Returns a summary dict of flux, rate and MFPT averaged over the last
        save_last saved iterations.
        """
        if not self.has_state_definition:
            raise RuntimeError(
                "rite_weight_rate_iter needs a source/sink state definition. "
                "Pass either 'trans_from_state_path' + 'trans_to_state_path' "
                "+ 'source_label' + 'sink_label', or the seg_*_source/sink "
                "index files, in the config given to rite_weight_model(). For "
                "the plain equilibrium calculation use rite_weight_iter.")

        if clusters is None or total_iterations is None or weightout_fq is None:
            raise TypeError("rite_weight_rate_iter requires clusters, "
                            "total_iterations and weightout_fq")

        if weights_started is None:
            total_segs = len(self.trans_from_feat)
            weights_started = np.full(total_segs, 1.0 / total_segs)

        self.total_clusters = clusters
        self.clusterer = SourceSinkRandomClustering(
            self.trans_from_feat, self.trans_to_feat, self.total_clusters, seed,
            seg_from_source=self.states['seg_from_source'],
            seg_to_source=self.states['seg_to_source'],
            seg_from_sink=self.states['seg_from_sink'],
            seg_to_sink=self.states['seg_to_sink'],
            seg_from_inter=self.states['seg_from_inter'],
            seg_to_inter=self.states['seg_to_inter'])

        # Intermediate-only reference set; leave the equilibrium one intact.
        ref_segs_feat = self.ref_segs_feat_rate.copy()

        total_segs = len(self.trans_from_feat)
        n_saves = (total_iterations + weightout_fq - 1) // weightout_fq  # see rite_weight_iter

        with h5py.File(output_file + ".h5", "w") as h5file:
            weights_history = h5file.create_dataset(
                "weights_history",
                shape=(n_saves, total_segs),
                dtype=np.float32,
                chunks=(1, total_segs),
                compression="gzip"
            )
            flux_history = h5file.create_dataset(
                "target_flux", shape=(n_saves, 1), dtype=np.float64)
            mfpt_history = h5file.create_dataset(
                "mfpt", shape=(n_saves, 1), dtype=np.float64)

            h5file.attrs["clusters"] = clusters
            h5file.attrs["total_iterations"] = total_iterations
            h5file.attrs["learning_rate"] = learning_rate
            h5file.attrs["seed"] = seed
            h5file.attrs["weightout_fq"] = weightout_fq
            h5file.attrs["smoothing_factor"] = smoothing_factor
            h5file.attrs["smoothing_factor_nn"] = smoothing_factor_nn
            h5file.attrs["lag_time"] = lag_time
            h5file.attrs["mode"] = "rate"

            weights_in = weights_started
            last_save_idx = -1
            start_time = time.time()
            self._last_progress_len = 0

            for reweight_iteration in range(total_iterations):
                pSS, trans_index_pair, reason = self._solve_steady_state(
                    weights_in, ref_segs_feat, max_resample_attempts,
                    source_sink=True)
                if pSS is None:
                    if verbose:
                        self._finish_progress()
                    self._report_failure(reweight_iteration, reason,
                                         max_resample_attempts, smoothing_factor,
                                         smoothing_factor_nn)
                    break

                # Flux into the sink == pSS[sink] at stationarity (the
                # balance equation pSS = pSS @ T applied at the sink index).
                flux = float(pSS[self.clusterer.sink_index])

                # Keep source and sink at the internal ratios they were given:
                # the source distribution is the recycling distribution.
                no_smooth = None if smooth_macrostates else (
                    self.clusterer.source_index, self.clusterer.sink_index)

                weights_in = reweights_calculate(weights_in, trans_index_pair, pSS,
                                                 learning_rate, smoothing_factor,
                                                 no_smooth_states=no_smooth)
                weights_in = self._smooth_weights_knn_region(
                    weights_in, smoothing_factor_nn,
                    restrict_to=None if smooth_macrostates
                    else self.states['seg_from_inter'])

                if reweight_iteration % weightout_fq == 0:
                    last_save_idx = reweight_iteration // weightout_fq
                    weights_history[last_save_idx, :] = weights_in.astype(np.float32)
                    flux_history[last_save_idx, 0] = flux
                    mfpt_history[last_save_idx, 0] = (lag_time / flux - lag_time
                                                      if flux > 0 else np.nan)
                    if last_save_idx % 10 == 0:
                        h5file.flush()
                    if verbose:
                        mfpt_now = lag_time / flux - lag_time if flux > 0 else float('nan')
                        self._report_progress(
                            reweight_iteration, total_iterations, start_time,
                            extra="flux=%.4g  mfpt=%.4g" % (flux, mfpt_now))
            else:
                if verbose and total_iterations > 0:
                    # Final line always shows true completion, even if
                    # the last save fell short of the true last iteration.
                    mfpt_now = lag_time / flux - lag_time if flux > 0 else float('nan')
                    self._report_progress(
                        total_iterations - 1, total_iterations, start_time,
                        extra="flux=%.4g  mfpt=%.4g" % (flux, mfpt_now))
                if verbose:
                    self._finish_progress()

            h5file.flush()

            summary = {'flux_avg_last': np.nan, 'mfpt_avg_last': np.nan,
                       'rate_avg_last': np.nan, 'n_saved': last_save_idx + 1}

            if last_save_idx >= 0:
                num_saved = last_save_idx + 1
                self._save_average(weights_history, last_save_idx, save_last,
                                   output_file)

                flux_all = np.array(flux_history[:num_saved, 0])
                np.save(output_file + "_flux.npy", flux_all)
                np.save(output_file + "_mfpt.npy",
                        np.array(mfpt_history[:num_saved, 0]))

                tail = flux_all[num_saved - min(save_last, num_saved):]
                tail = tail[np.isfinite(tail)]
                if tail.size:
                    flux_avg = float(tail.mean())
                    summary['flux_avg_last'] = flux_avg
                    summary['rate_avg_last'] = flux_avg / (lag_time * (1 - flux_avg))
                    summary['mfpt_avg_last'] = (lag_time / flux_avg - lag_time
                                                if flux_avg > 0 else np.nan)

            h5file.attrs["flux_avg_last"] = summary['flux_avg_last']
            h5file.attrs["mfpt_avg_last"] = summary['mfpt_avg_last']

        return summary

    def _smooth_weights_knn_region(self, weights, smoothing_factor_nn=0.01,
                                   restrict_to=None):
        """kNN weight smoothing, optionally confined to the intermediate region.

        `restrict_to=None` reproduces `smooth_weights_knn` exactly (neighbors
        drawn from all segments). Passing `self.states['seg_from_inter']`
        excludes source/sink from the smoothing AND from being used as a
        neighbor -- intermediate segments are smoothed using only other
        intermediate segments, which is what a rate run wants.
        """
        if smoothing_factor_nn <= 0:
            return weights

        if restrict_to is None:
            return self.smooth_weights_knn(weights, smoothing_factor_nn)

        self._ensure_knn_inter(restrict_to)

        neighbor_avg = np.mean(weights[self.knn_indices_inter], axis=1)
        smoothed = weights.copy()
        smoothed[restrict_to] = (
            (1.0 - smoothing_factor_nn) * weights[restrict_to]
            + smoothing_factor_nn * neighbor_avg
        )

        smoothed = np.clip(smoothed, 0.0, None)
        total = smoothed.sum()
        smoothed /= total

        return smoothed
