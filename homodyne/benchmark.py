"""Scan reconstruction settings (Fock cutoff, number of bins) and time them."""
from __future__ import annotations

import time

import numpy as np
from tqdm.auto import tqdm

from .bme import reconstruct_bme
from .mle import reconstruct_mle

_METHODS = {"mle": reconstruct_mle, "bme": reconstruct_bme}


def benchmark(method, thetas, x_values, N_values, bin_values, **kwargs):
    """Run a reconstruction on a grid of (N, num_bins).

    Parameters
    ----------
    method : ``'mle'`` or ``'bme'``.
    thetas, x_values : the data, as for :func:`reconstruct_mle`.
    N_values, bin_values : grids of Fock cutoffs and bin numbers.
    **kwargs : passed on to the reconstruction function.

    Returns
    -------
    delta_ll : ndarray, shape (len(N_values), len(bin_values))
        Log-likelihood per sample relative to the best grid point
        (final value for MLE, posterior mean for BME).
    runtimes : ndarray, same shape, in seconds.
    """
    reconstruct = _METHODS[method]
    if method == "mle":
        kwargs.setdefault("verbose", False)

    log_l = np.zeros((len(N_values), len(bin_values)))
    runtimes = np.zeros_like(log_l)
    with tqdm(total=log_l.size, desc=f"{method.upper()} benchmark") as bar:
        for i, N in enumerate(N_values):
            for j, nb in enumerate(bin_values):
                start = time.perf_counter()
                result = reconstruct(thetas, x_values, N=N, num_bins=nb, **kwargs)
                runtimes[i, j] = time.perf_counter() - start
                log_l[i, j] = result.log_likelihood
                bar.update()

    per_sample = log_l / np.size(x_values)
    return per_sample - per_sample.max(), runtimes
