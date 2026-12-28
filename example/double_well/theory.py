"""Analytic reference results for the double_well tutorial.

Shared by generate_data.py and double_well_tutorial.ipynb so both agree on
the same physical parameters. Potential (kT units): U(x) = H*(x**2-1)**2,
two wells at x = +-1 separated by a barrier of height H at x=0. Dynamics
are overdamped Langevin with diffusion constant D:
    dx = -D*U'(x)*dt + sqrt(2*D*dt)*xi(t)
"""
import numpy as np
from scipy.integrate import quad

H = 3.0      # barrier height, kT
D = 1.0      # diffusion constant
X_S = 0.5    # |x| >= X_S is source/sink; |x| < X_S is intermediate
L = 3.0      # integration limit, far outside the wells


def U(x):
    """Potential energy, kT units."""
    x = np.asarray(x, dtype=np.float64)
    return H * (x ** 2 - 1.0) ** 2


def dU(x):
    """dU/dx, used by the Brownian-dynamics integrator."""
    x = np.asarray(x, dtype=np.float64)
    return 4.0 * H * x * (x ** 2 - 1.0)


def equilibrium_density(x):
    """Exact equilibrium (Boltzmann) density, normalised on [-L, L]."""
    Z, _ = quad(lambda y: np.exp(-U(y)), -L, L)
    return np.exp(-U(np.asarray(x))) / Z


def theoretical_mfpt():
    """Exact MFPT: source (x <= -X_S) -> sink boundary (x = +X_S).

    Standard 1D overdamped-Langevin quadrature (Gardiner / Risken),
    averaged over the source region's Boltzmann-weighted distribution.
    """
    def tau(x):
        def inner(y):
            return quad(lambda z: np.exp(-U(z)), -L, y)[0]
        outer, _ = quad(lambda y: np.exp(U(y)) * inner(y), x, X_S)
        return outer / D

    numerator, _ = quad(lambda x: tau(x) * np.exp(-U(x)), -L, -X_S)
    denominator, _ = quad(lambda x: np.exp(-U(x)), -L, -X_S)
    return numerator / denominator


def theoretical_committor(edges, lag_time, dt, n_grid=1201):
    """Exact committor to the source, averaged over each bin in `edges`.

    Source and sink visits are detected once per lag_time. dt is the
    integration time step.
    """
    x = np.linspace(-2.2, 2.2, n_grid)
    mean = x - D * dU(x) * dt
    P = np.exp(-(x[None, :] - mean[:, None]) ** 2 / (4.0 * D * dt))
    P /= P.sum(axis=1, keepdims=True)
    P = np.linalg.matrix_power(P, int(round(lag_time / dt)))

    source, sink = x <= -X_S, x >= X_S
    inter = ~(source | sink)
    q = np.linalg.solve(np.eye(inter.sum()) - P[np.ix_(inter, inter)],
                        P[np.ix_(inter, source)].sum(axis=1))

    w = np.exp(-U(x[inter]))
    bins = np.digitize(x[inter], edges) - 1
    n_bins = len(edges) - 1
    return (np.bincount(bins, w * q, minlength=n_bins)
            / np.bincount(bins, w, minlength=n_bins))
