"""Bayesian mean estimation (BME) of the density matrix.

The posterior pi(rho) ~ L(rho) pi_0(rho) is sampled with Metropolis-Hastings
(Blume-Kohout, New J. Phys. 12, 043034 (2010)). States are parametrised by a
lower-triangular matrix T, rho = T^dagger T / Tr(T^dagger T), which keeps every
proposal a valid density matrix. The prior is flat in T. A proposal
T' = T + epsilon * dT, with dT complex standard normal, is accepted with
probability min(1, L(rho') / L(rho)). The estimate is the mean of the chain
after discarding a burn-in.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from tqdm.auto import trange

from .fock import bin_quadratures, log_likelihood, quadrature_overlaps


@dataclass
class BMEResult:
    rho: np.ndarray               #: posterior-mean density matrix (N, N)
    log_likelihoods: np.ndarray   #: log-likelihood along the chain (after burn-in)
    acceptance_rate: float

    @property
    def log_likelihood(self) -> float:
        """Mean log-likelihood of the posterior samples."""
        return float(np.mean(self.log_likelihoods))


def _rho_from_T(T):
    X = T.conj().T @ T
    return X / np.trace(X).real


def reconstruct_bme(thetas, x_values, N=10, num_bins=200, n_steps=10000, epsilon=0.01,
                    burn_in=0.2, x_range=None, seed=None, progress=False) -> BMEResult:
    """Reconstruct a density matrix from homodyne data with BME.

    Parameters
    ----------
    thetas : array, shape (M,)      LO phases (rad).
    x_values : array, shape (M, K)  quadratures for each phase.
    N : Fock-space cutoff.
    num_bins : number of histogram bins.
    n_steps : length of the Markov chain.
    epsilon : proposal step size.
    burn_in : fraction of the chain discarded before averaging.
    x_range : histogram range, defaults to the data range.
    seed : random seed for reproducibility.
    progress : show a progress bar.
    """
    rng = np.random.default_rng(seed)
    centers, counts = bin_quadratures(x_values, num_bins, x_range)
    psi = quadrature_overlaps(thetas, centers, N)

    T = np.eye(N, dtype=complex) / np.sqrt(N)        # maximally mixed start
    rho = _rho_from_T(T)
    logL = log_likelihood(rho, psi, counts)

    n_burn = int(burn_in * (n_steps + 1))
    rho_sum = np.zeros((N, N), dtype=complex)
    logLs = []
    accepted = 0

    for step in trange(n_steps + 1, disable=not progress, desc="BME"):
        if step > 0:
            dT = np.tril(rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N)))
            T_new = T + epsilon * dT
            rho_new = _rho_from_T(T_new)
            logL_new = log_likelihood(rho_new, psi, counts)
            if np.log(rng.random()) < logL_new - logL:
                T, rho, logL = T_new, rho_new, logL_new
                accepted += 1
        if step >= n_burn:
            rho_sum += rho
            logLs.append(logL)

    rho_est = rho_sum / len(logLs)
    rho_est = 0.5 * (rho_est + rho_est.conj().T)
    rho_est /= np.trace(rho_est).real
    return BMEResult(rho=rho_est, log_likelihoods=np.array(logLs),
                     acceptance_rate=accepted / max(n_steps, 1))
