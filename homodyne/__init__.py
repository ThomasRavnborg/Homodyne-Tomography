"""Homodyne tomography: from raw homodyne data to density matrices and Wigner functions.

Typical use::

    import homodyne as hd

    thetas, x = hd.load_quadratures("data/dataframes/091027/cat2.csv")
    result = hd.reconstruct_mle(thetas, x, N=15, num_bins=400)
    W = hd.rho_to_wigner(result.rho, xvec)

Modules
-------
preprocessing : raw LeCroy traces -> calibrated quadratures (and CSV I/O)
fock          : quadrature eigenstates, binning and the likelihood
mle           : iterative maximum-likelihood reconstruction
bme           : Bayesian mean estimation (Metropolis-Hastings)
wigner        : density matrix <-> Wigner function
benchmark     : scan Fock cutoff / number of bins
plotting      : figures used in the demo notebook
"""
from .benchmark import benchmark
from .bme import BMEResult, reconstruct_bme
from .fock import bin_quadratures, log_likelihood, quadrature_overlaps
from .mle import MLEResult, reconstruct_mle
from .preprocessing import (
    ANGLES_DEG,
    compute_quadratures,
    find_mode_center,
    load_quadratures,
    process_raw_data,
    read_state,
    save_quadratures,
    temporal_mode,
)
from .wigner import rho_to_wigner, wigner_to_rho

__all__ = [
    "ANGLES_DEG", "BMEResult", "MLEResult", "benchmark", "bin_quadratures",
    "compute_quadratures", "find_mode_center", "load_quadratures", "log_likelihood",
    "process_raw_data", "quadrature_overlaps", "read_state", "reconstruct_bme",
    "reconstruct_mle", "rho_to_wigner", "save_quadratures", "temporal_mode", "wigner_to_rho",
]
