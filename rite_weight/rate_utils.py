"""Post-processing of the flux trace written by rite_weight_rate_iter."""

import numpy as np
import h5py


def flux_to_mfpt(target_flux, lag_time=1.0):
    """MFPT source -> sink, in the same time units as `lag_time`.

    MFPT = lag_time / flux - lag_time; the recycling step is not counted.
    """
    flux = np.asarray(target_flux, dtype=float)
    with np.errstate(divide='ignore', invalid='ignore'):
        return float(lag_time) / flux - float(lag_time)


def flux_to_rate(target_flux, lag_time=1.0):
    """Rate constant source -> sink (1 / MFPT), in inverse units of `lag_time`."""
    flux = np.asarray(target_flux, dtype=float)
    with np.errstate(divide='ignore', invalid='ignore'):
        return flux / (float(lag_time) * (1 - flux))


def average_last(values, n_last=10):
    """Mean of the last `n_last` finite entries of a 1-D trace."""
    values = np.asarray(values, dtype=float).ravel()
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return np.nan
    return float(finite[-min(n_last, finite.size):].mean())


def read_flux_history(h5_path, dataset='target_flux'):
    """Return (iterations, flux) from a rate run's results file."""
    with h5py.File(h5_path, 'r') as f:
        if dataset not in f:
            raise KeyError(
                "'%s' not found in %s. Was this file written by "
                "rite_weight_rate_iter? (the equilibrium rite_weight_iter "
                "does not record a flux)" % (dataset, h5_path))
        flux = np.array(f[dataset]).ravel()
        weightout_fq = int(f.attrs.get('weightout_fq', 1))

    # Flux is always > 0 at a valid steady state, so a 0 here is an
    # unwritten row left by a run that stopped early -- drop it and
    # everything after it.
    saved = np.flatnonzero(flux > 0)
    flux = flux[:saved[-1] + 1] if saved.size else flux[:0]

    iterations = np.arange(len(flux), dtype=np.int64) * weightout_fq
    return iterations, flux


def mfpt_from_h5(h5_path, lag_time=1.0, dataset='target_flux',
                 time_per_lag=1.0):
    """MFPT against iteration.

    lag_time converts flux to MFPT; time_per_lag then rescales to physical
    units (e.g. 0.0002 for a 0.2 ns lag in microseconds). Set only one of them
    to a non-unit value, or the conversion is applied twice.
    """
    iterations, flux = read_flux_history(h5_path, dataset=dataset)
    mfpt = flux_to_mfpt(flux, lag_time) * float(time_per_lag)
    return iterations, mfpt


def rate_from_h5(h5_path, lag_time=1.0, dataset='target_flux',
                 time_per_lag=1.0):
    """Rate against iteration. See mfpt_from_h5."""
    iterations, flux = read_flux_history(h5_path, dataset=dataset)
    rate = flux_to_rate(flux, lag_time) / float(time_per_lag)
    return iterations, rate


def summarize(h5_path, lag_time=1.0, n_last=10, time_per_lag=1.0):
    """Flux, MFPT and rate averaged over the last n_last saved iterations."""
    iterations, flux = read_flux_history(h5_path)
    flux_avg = average_last(flux, n_last)
    return {
        'n_saved': int(len(flux)),
        'last_iteration': int(iterations[-1]) if len(iterations) else -1,
        'flux_avg_last': flux_avg,
        'mfpt_avg_last': flux_to_mfpt(flux_avg, lag_time) * float(time_per_lag),
        'rate_avg_last': flux_to_rate(flux_avg, lag_time) / float(time_per_lag),
        'n_last_used': int(min(n_last, np.isfinite(flux).sum())),
    }
