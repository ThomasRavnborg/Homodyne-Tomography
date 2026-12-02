"""Conversion between density matrices (Fock basis) and Wigner functions.

Convention: x = (a + a^dagger)/sqrt(2), p = (a - a^dagger)/(i sqrt(2)), so the
vacuum Wigner function is exp(-x^2 - p^2)/pi (the same as ``qutip.wigner``).

Wigner arrays are indexed ``W[p_index, x_index]``, which is what
``matplotlib.pyplot.contourf(xvec, pvec, W)`` expects.
"""
from __future__ import annotations

import numpy as np
from scipy.special import eval_genlaguerre, gammaln


def wigner_mn(X, P, m, n):
    """Wigner function of the operator |m><n| on a grid ``X, P``."""
    if m < n:
        return np.conj(wigner_mn(X, P, n, m))
    r2 = X ** 2 + P ** 2
    coeff = (-1) ** n * np.exp(0.5 * ((m - n) * np.log(2) + gammaln(n + 1) - gammaln(m + 1)))
    return (coeff / np.pi) * np.exp(-r2) * (X - 1j * P) ** (m - n) * eval_genlaguerre(n, m - n, 2 * r2)


def rho_to_wigner(rho, xvec, pvec=None):
    """Wigner function W(x, p) of a density matrix.

    Parameters
    ----------
    rho : array, shape (N, N)
    xvec, pvec : 1D grids. ``pvec`` defaults to ``xvec``.

    Returns
    -------
    W : ndarray, shape (len(pvec), len(xvec))
    """
    rho = np.asarray(rho)
    pvec = xvec if pvec is None else pvec
    X, P = np.meshgrid(xvec, pvec)
    W = np.zeros(X.shape)
    for m in range(rho.shape[0]):
        W += np.real(rho[m, m] * wigner_mn(X, P, m, m))
        for n in range(m):
            # rho_nm W_nm is the complex conjugate of rho_mn W_mn
            W += 2 * np.real(rho[m, n] * wigner_mn(X, P, m, n))
    return W


def wigner_to_rho(W, xvec, pvec, N):
    """Density matrix (cutoff N) from a Wigner function on a grid.

    Uses rho_mn = 2 pi * integral W(x, p) W_nm(x, p) dx dp, evaluated with the
    trapezoidal rule. ``W`` must be indexed ``W[p_index, x_index]``.
    """
    X, P = np.meshgrid(xvec, pvec)
    rho = np.zeros((N, N), dtype=complex)
    for m in range(N):
        for n in range(m + 1):
            integrand = W * wigner_mn(X, P, n, m)
            rho[m, n] = 2 * np.pi * np.trapezoid(np.trapezoid(integrand, xvec, axis=1), pvec)
            rho[n, m] = np.conj(rho[m, n])
    return rho
