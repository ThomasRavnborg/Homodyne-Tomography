"""Iterative maximum-likelihood estimation (iMLE) of the density matrix.

Implements the R rho R algorithm (Lvovsky, J. Opt. B 6, S556 (2004)):

    R(rho) = sum_{m,b} c_mb / P(x_b; theta_m) |theta_m, x_b><theta_m, x_b|
    rho^(k+1) = N[ R(rho^(k)) rho^(k) R(rho^(k)) ]

starting from the maximally mixed state.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .fock import bin_quadratures, probabilities, quadrature_overlaps


@dataclass
class MLEResult:
    rho: np.ndarray                                 #: final density matrix (N, N)
    log_likelihoods: np.ndarray                     #: log-likelihood per iteration
    rhos: list = field(repr=False, default_factory=list)  #: rho after each iteration (starting with rho^(0))
    converged: bool = False

    @property
    def log_likelihood(self) -> float:
        return float(self.log_likelihoods[-1])


def reconstruct_mle(thetas, x_values, N=10, num_bins=150, max_iters=200, tol=1e-1,
                    x_range=None, verbose=True) -> MLEResult:
    """Reconstruct a density matrix from homodyne data with iMLE.

    Parameters
    ----------
    thetas : array, shape (M,)      LO phases (rad).
    x_values : array, shape (M, K)  quadratures for each phase.
    N : Fock-space cutoff.
    num_bins : number of histogram bins.
    max_iters : maximum number of iterations.
    tol : stop when the log-likelihood changes by less than ``tol``.
    x_range : histogram range, defaults to the data range.
    verbose : print a message on convergence.
    """
    centers, counts = bin_quadratures(x_values, num_bins, x_range)
    psi = quadrature_overlaps(thetas, centers, N)

    rho = np.eye(N, dtype=complex) / N
    rhos, log_likelihoods = [rho], []
    converged = False

    for it in range(max_iters):
        p = np.maximum(probabilities(rho, psi), 1e-15)
        log_likelihoods.append(np.sum(counts * np.log(p)))

        R = np.einsum("mnb,mb,mkb->nk", psi, counts / p, psi.conj())
        rho = R @ rho @ R
        rho = 0.5 * (rho + rho.conj().T)
        rho /= np.trace(rho).real
        rhos.append(rho)

        if it > 0 and abs(log_likelihoods[-1] - log_likelihoods[-2]) < tol:
            converged = True
            if verbose:
                print(f"iMLE converged after {it} iterations, log-likelihood = {log_likelihoods[-1]:.3f}")
            break
    else:
        if verbose:
            print(f"iMLE reached max_iters={max_iters} without converging.")

    return MLEResult(rho=rho, log_likelihoods=np.array(log_likelihoods), rhos=rhos, converged=converged)
