"""Quadrature eigenstates in the Fock basis, histogramming and the likelihood.

Shared building blocks for the MLE and BME reconstructions. The probability of
measuring quadrature value ``x`` at LO phase ``theta`` is

    P(x; theta) = <theta, x| rho |theta, x>,

    <n|theta, x> = exp(-i n theta) * pi^(-1/4) * H_n(x) / sqrt(2^n n!) * exp(-x^2 / 2).
"""
from __future__ import annotations

import numpy as np


def fock_wavefunctions(x, N):
    """Harmonic-oscillator eigenfunctions psi_n(x) for n = 0..N-1.

    Uses the stable three-term recurrence instead of explicit Hermite
    polynomials, so large cutoffs do not overflow.

    Returns an array of shape (N, len(x)).
    """
    x = np.atleast_1d(np.asarray(x, dtype=float))
    psi = np.zeros((N, x.size))
    psi[0] = np.pi ** -0.25 * np.exp(-x ** 2 / 2)
    if N > 1:
        psi[1] = np.sqrt(2) * x * psi[0]
    for n in range(2, N):
        psi[n] = np.sqrt(2 / n) * x * psi[n - 1] - np.sqrt((n - 1) / n) * psi[n - 2]
    return psi


def quadrature_overlaps(thetas, x, N):
    """Overlaps <n|theta, x> for all phases, quadrature values and Fock states.

    Parameters
    ----------
    thetas : array, shape (M,)  LO phases (rad).
    x : array, shape (B,)       quadrature values (e.g. histogram bin centres).
    N : int                     Fock-space cutoff.

    Returns
    -------
    ndarray, complex, shape (M, N, B)
    """
    thetas = np.atleast_1d(thetas)
    phases = np.exp(-1j * np.outer(thetas, np.arange(N)))          # (M, N)
    return phases[:, :, None] * fock_wavefunctions(x, N)[None]     # (M, N, B)


def bin_quadratures(x_values, num_bins=200, x_range=None):
    """Histogram quadrature values per angle on a common grid.

    Parameters
    ----------
    x_values : array, shape (M, K)  quadratures for M angles.
    num_bins : number of bins.
    x_range : (min, max) or None for the global data range.

    Returns
    -------
    bin_centers : ndarray, shape (num_bins,)
    counts : ndarray, shape (M, num_bins)
    """
    x_values = np.atleast_2d(x_values)
    if x_range is None:
        x_range = (x_values.min(), x_values.max())
    edges = np.linspace(*x_range, num_bins + 1)
    counts = np.stack([np.histogram(row, bins=edges)[0] for row in x_values])
    return 0.5 * (edges[:-1] + edges[1:]), counts


def probabilities(rho, overlaps):
    """P(x_b; theta_m) = <theta_m, x_b| rho |theta_m, x_b>, shape (M, B)."""
    return np.einsum("mnb,nk,mkb->mb", overlaps.conj(), rho, overlaps).real


def log_likelihood(rho, overlaps, counts, eps=1e-15):
    """Binned log-likelihood  sum_{m,b} c_mb log P(x_b; theta_m)."""
    p = np.maximum(probabilities(rho, overlaps), eps)
    return float(np.sum(counts * np.log(p)))
