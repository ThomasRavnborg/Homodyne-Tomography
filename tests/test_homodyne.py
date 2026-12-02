import numpy as np
import pytest

import homodyne as hd
from homodyne.fock import fock_wavefunctions


def sample_fock1_quadratures(n_angles=6, n_samples=20000, seed=0):
    """Quadratures of the single-photon state |1> (phase independent).

    For |1>, P(x) ~ x^2 exp(-x^2), so x^2 ~ Gamma(3/2, 1) with a random sign.
    """
    rng = np.random.default_rng(seed)
    thetas = np.linspace(0, np.pi, n_angles, endpoint=False)
    x = np.sqrt(rng.gamma(1.5, 1.0, (n_angles, n_samples))) * rng.choice([-1, 1], (n_angles, n_samples))
    return thetas, x


def random_density_matrix(N, seed=1):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N))
    rho = A @ A.conj().T
    return rho / np.trace(rho)


def test_fock_wavefunctions_orthonormal():
    x = np.linspace(-12, 12, 4001)
    psi = fock_wavefunctions(x, 30)
    gram = psi @ psi.T * (x[1] - x[0])
    np.testing.assert_allclose(gram, np.eye(30), atol=1e-8)


def test_wigner_matches_qutip():
    qutip = pytest.importorskip("qutip")
    rho = random_density_matrix(8)
    xvec = np.linspace(-4, 4, 81)
    W_ref = qutip.wigner(qutip.Qobj(rho), xvec, xvec)
    np.testing.assert_allclose(hd.rho_to_wigner(rho, xvec), W_ref, atol=1e-10)


def test_wigner_roundtrip():
    rho = random_density_matrix(5)
    xvec = np.linspace(-7, 7, 301)
    rho_back = hd.wigner_to_rho(hd.rho_to_wigner(rho, xvec), xvec, xvec, 5)
    np.testing.assert_allclose(rho_back, rho, atol=1e-6)


def test_quadratures_vacuum_normalisation():
    rng = np.random.default_rng(0)
    traces = rng.standard_normal((4, 5000, 64))      # 3 "angles" + vacuum
    traces[:3, :, 30] *= 3                           # excess variance at t0
    x = hd.compute_quadratures(traces, dt=1e-9)
    assert hd.find_mode_center(traces) == 30
    assert x.shape == (3, 5000)
    assert np.var(x[0]) > 0.5                        # signal is noisier than vacuum


def test_csv_roundtrip(tmp_path):
    x = np.random.default_rng(0).standard_normal((12, 50))
    hd.save_quadratures(tmp_path / "s.csv", x)
    thetas, x_back = hd.load_quadratures(tmp_path / "s.csv")
    np.testing.assert_allclose(thetas, np.deg2rad(hd.ANGLES_DEG))
    np.testing.assert_allclose(x_back, x)


def test_mle_recovers_single_photon():
    thetas, x = sample_fock1_quadratures()
    result = hd.reconstruct_mle(thetas, x, N=6, num_bins=100, max_iters=500, tol=1e-3, verbose=False)
    assert np.real(result.rho[1, 1]) > 0.95
    assert np.all(np.diff(result.log_likelihoods) > -1e-6)   # iMLE is monotone


def test_bme_recovers_single_photon():
    thetas, x = sample_fock1_quadratures()
    result = hd.reconstruct_bme(thetas, x, N=4, num_bins=100, n_steps=4000, epsilon=0.05, seed=0)
    assert np.real(result.rho[1, 1]) > 0.9
    np.testing.assert_allclose(np.trace(result.rho), 1)
