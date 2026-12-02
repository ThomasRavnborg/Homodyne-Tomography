"""Plotting helpers for traces, quadratures, Wigner functions and benchmarks."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation
from matplotlib.ticker import AutoMinorLocator

from .preprocessing import temporal_mode
from .wigner import rho_to_wigner

DEFAULT_XVEC = np.linspace(-4, 4, 200)
_W_LIM = 1 / np.pi


def set_style():
    """Apply the serif, inward-tick plotting style used throughout the notebook."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif"],
        "mathtext.fontset": "cm",
        "font.size": 14,
        "axes.labelsize": 16,
        "axes.titlesize": 16,
        "legend.fontsize": 13,
        "xtick.labelsize": 13,
        "ytick.labelsize": 13,
        "axes.linewidth": 1.2,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "figure.dpi": 100,
        "savefig.dpi": 300,
    })


def style_axes(ax, gridlines=False, minimalist=True):
    """Minor ticks, optional grid, and (if ``minimalist``) no top/right spines."""
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    if minimalist:
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(which="both", top=False, right=False)
    else:
        ax.tick_params(which="both", direction="in", top=True, right=True)
        ax.tick_params(which="major", length=7, width=1.2)
        ax.tick_params(which="minor", length=4, width=1)
    if gridlines:
        ax.grid(True, which="major", linestyle="--", linewidth=0.6, alpha=0.7)
        ax.grid(True, which="minor", linestyle=":", linewidth=0.5, alpha=0.4)
    return ax


def _axes(ax, figsize=(7, 5)):
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    return ax


# ---------------------------------------------------------------------------
# Raw data and quadratures
# ---------------------------------------------------------------------------
def plot_mode_selection(traces, dt, t0_index, angles_deg=None, bandwidth=9e6):
    """Trace variance versus time for each angle, next to the chosen temporal mode."""
    n_angles = traces.shape[0] - 1
    angles_deg = np.arange(n_angles) * 15 if angles_deg is None else angles_deg
    t_ns = np.arange(traces.shape[-1]) * dt * 1e9

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    for i in range(n_angles):
        ax1.plot(t_ns, traces[i].var(axis=0), label=f"{angles_deg[i]:g}°")
    ax1.axvline(t_ns[t0_index], color="k", ls=":", lw=1)
    ax1.legend(ncol=2, fontsize=10)
    ax1.set(title="Trace variance per LO angle", xlabel="Time (ns)", ylabel="Variance")
    style_axes(ax1, gridlines=True)

    ax2.plot(t_ns, temporal_mode(t_ns * 1e-9, t_ns[t0_index] * 1e-9, bandwidth))
    ax2.set(title="Temporal mode $f(t)$", xlabel="Time (ns)", ylabel="Amplitude")
    style_axes(ax2, gridlines=True)
    fig.tight_layout()
    return fig


def plot_quadrature_histograms(thetas, x_values, bins=100, ax=None):
    """Overlayed histograms of the quadrature values for each LO phase."""
    ax = _axes(ax, (8, 5))
    for theta, x in zip(thetas, x_values):
        ax.hist(x, bins=bins, alpha=0.4, label=f"{np.rad2deg(theta):.0f}°")
    ax.legend(ncol=2, fontsize=10)
    ax.set(title="Quadrature distributions", xlabel=r"Quadrature value $x_\theta$", ylabel="Counts")
    return style_axes(ax, gridlines=True)


def plot_convergence(log_likelihoods, n_samples, split=10):
    """iMLE log-likelihood per sample (relative to the final value) vs. iteration.

    Two panels: the first ``split`` iterations and the remainder.
    """
    per_sample = np.asarray(log_likelihoods) / n_samples
    delta = per_sample - per_sample.max()
    it = np.arange(len(delta))
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, sl in zip(axes, (slice(0, split), slice(split, None))):
        ax.plot(it[sl], delta[sl], marker="o", lw=1.5)
        ax.set(xlabel="Iteration", title="Convergence of iMLE")
        style_axes(ax, gridlines=True)
    axes[0].set_ylabel(r"$\Delta \log\mathcal{L}$ per sample")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# States
# ---------------------------------------------------------------------------
def plot_wigner(W, xvec=DEFAULT_XVEC, pvec=None, ax=None, title="Wigner function"):
    """Filled-contour plot of a Wigner function ``W[p, x]`` on a fixed +/- 1/pi scale."""
    pvec = xvec if pvec is None else pvec
    ax = _axes(ax, (7, 6))
    levels = np.linspace(-_W_LIM, _W_LIM, 41)
    cf = ax.contourf(xvec, pvec, W, levels=levels, cmap="seismic", alpha=0.8,
                     vmin=-_W_LIM, vmax=_W_LIM, extend="both")
    cbar = ax.figure.colorbar(cf, ax=ax, ticks=[-_W_LIM, 0, _W_LIM])
    cbar.ax.set_yticklabels([r"$-1/\pi$", "0", r"$1/\pi$"])
    ax.spines["left"].set_position("zero")
    ax.spines["bottom"].set_position("zero")
    ticks = [t for t in range(int(np.floor(xvec[0])) + 1, int(np.ceil(xvec[-1]))) if t != 0]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_aspect("equal")
    ax.set_title(title)
    return style_axes(ax)


def plot_photon_statistics(rho, ax=None, title="Photon statistics"):
    """Stem plot of the photon-number distribution diag(rho)."""
    ax = _axes(ax, (6, 5))
    pn = np.real(np.diag(rho))
    n = np.arange(len(pn))
    ax.vlines(n, 0, pn, colors="C0", linestyles="dashed")
    ax.plot(n, pn, "o", color="C0")
    ax.set(xlabel=r"Fock state $|n\rangle$", ylabel="Probability", title=title, ylim=(0, 1))
    ax.set_xticks(n)
    style_axes(ax)
    ax.xaxis.set_minor_locator(plt.NullLocator())
    return ax


def plot_state(rho, xvec=DEFAULT_XVEC, title=None):
    """Wigner function and photon statistics of ``rho`` side by side."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [1.5, 1]})
    plot_wigner(rho_to_wigner(rho, xvec), xvec, ax=ax1)
    plot_photon_statistics(rho, ax=ax2)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig


def animate_reconstruction(rhos, xvec=DEFAULT_XVEC, interval=100):
    """Animation of the Wigner function and photon statistics over iMLE iterations.

    Display in a notebook with ``IPython.display.HTML(anim.to_jshtml())``.
    """
    Ws = [rho_to_wigner(r, xvec) for r in rhos]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [1.5, 1]})
    plot_wigner(Ws[0], xvec, ax=ax1)

    def update(i):
        for c in list(ax1.collections):
            c.remove()
        cf = ax1.contourf(xvec, xvec, Ws[i], levels=np.linspace(-_W_LIM, _W_LIM, 41),
                          cmap="seismic", alpha=0.8, vmin=-_W_LIM, vmax=_W_LIM, extend="both")
        ax1.set_title(f"Wigner function (iteration {i})")
        ax2.clear()
        plot_photon_statistics(rhos[i], ax=ax2)
        return [cf]

    anim = animation.FuncAnimation(fig, update, frames=len(rhos), interval=interval, blit=False)
    plt.close(fig)
    return anim


# ---------------------------------------------------------------------------
# Benchmarks
# ---------------------------------------------------------------------------
def plot_benchmark(results, N_values, bin_values):
    """Heatmaps of relative log-likelihood and runtime for each method.

    ``results`` maps a method name to ``(delta_ll, runtimes)`` as returned by
    :func:`homodyne.benchmark.benchmark`. Colour scales are shared across methods.
    """
    names = list(results)
    ll_all = np.concatenate([results[k][0].ravel() for k in names])
    rt_all = np.concatenate([results[k][1].ravel() for k in names])
    fig, axs = plt.subplots(len(names), 2, figsize=(12, 4 * len(names)),
                            sharex=True, sharey=True, constrained_layout=True, squeeze=False)
    for row, name in enumerate(names):
        delta_ll, runtimes = results[name]
        c0 = axs[row, 0].pcolormesh(bin_values, N_values, delta_ll, shading="auto", cmap="viridis",
                                    vmin=ll_all.min(), vmax=ll_all.max())
        fig.colorbar(c0, ax=axs[row, 0])
        axs[row, 0].set_title(rf"$\Delta\log\mathcal{{L}}$ per sample ({name})")
        c1 = axs[row, 1].pcolormesh(bin_values, N_values, runtimes, shading="auto", cmap="magma",
                                    vmin=rt_all.min(), vmax=rt_all.max())
        fig.colorbar(c1, ax=axs[row, 1])
        axs[row, 1].set_title(f"Runtime ({name}, s)")
        axs[row, 0].set_ylabel("Fock cutoff N")
    for ax in axs[-1]:
        ax.set_xlabel("Number of bins")
        ax.set_xticks(bin_values)
    for ax in axs[:, 0]:
        ax.set_yticks(N_values)
    return fig
