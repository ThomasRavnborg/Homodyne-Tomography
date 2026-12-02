"""From raw oscilloscope traces to calibrated quadrature values.

Pipeline
--------
1. :func:`read_state` loads every LeCroy file of one measured state into an
   array of traces with shape ``(n_angles + 1, n_traces, n_time)``; the last
   entry along the first axis is the vacuum (shot-noise) reference.
2. :func:`find_mode_center` locates the photon-subtraction time ``t0`` as the
   peak of the trace variance.
3. :func:`compute_quadratures` projects each trace onto the temporal mode
   :func:`temporal_mode` and normalises to the vacuum, so that the vacuum has
   variance 1/2 (convention ``x = (a + a^dagger) / sqrt(2)``).

:func:`process_raw_data` runs the full pipeline over a folder tree and writes
one CSV of quadratures per state. It can also be run from the command line::

    python -m homodyne.preprocessing data/data-tora data/dataframes
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from natsort import natsorted
from tqdm import tqdm

from . import lecroy

#: Local-oscillator phases (degrees) used in the experiment.
ANGLES_DEG = np.arange(0, 166, 15)
#: OPO bandwidth (HWHM, Hz) setting the decay rate of the temporal mode.
OPO_BANDWIDTH = 9e6


def angle_labels(angles_deg=ANGLES_DEG) -> list[str]:
    """File/column labels for the LO angles, e.g. ``'000', '015', ...``."""
    return [f"{int(a):03d}" for a in angles_deg]


# ---------------------------------------------------------------------------
# Reading raw data
# ---------------------------------------------------------------------------
def _files_for_label(state_dir: Path, label: str) -> list[Path]:
    """Oscilloscope files for one angle label (``'000'`` ... or ``'vac'``)."""
    return natsorted(
        f for f in state_dir.iterdir()
        if f"C1cat{label}" in f.name or f"C1{label}" in f.name
    )


def read_state(state_dir, angles_deg=ANGLES_DEG):
    """Load all traces for one state from a folder of LeCroy files.

    Parameters
    ----------
    state_dir : path to a state folder, e.g. ``data/data-tora/091027/cat1``.
    angles_deg : LO angles to load. The vacuum (``'vac'``) is always appended.

    Returns
    -------
    traces : ndarray, shape (n_angles + 1, n_traces, n_time)
        Raw (unscaled) traces. ``traces[-1]`` is the vacuum reference.
    dt : float
        Sampling interval in seconds.
    """
    state_dir = Path(state_dir)
    traces, dt = [], None
    for label in angle_labels(angles_deg) + ["vac"]:
        files = _files_for_label(state_dir, label)
        if not files:
            raise FileNotFoundError(f"No files for angle '{label}' in {state_dir}")
        segments = []
        for f in files:
            meta, _, data = lecroy.read(f, scale=False)
            segments.append(data)
            dt = meta["horiz_interval"]
        traces.append(np.concatenate(segments, axis=0))
    return np.stack(traces).astype(float), dt


# ---------------------------------------------------------------------------
# Temporal-mode filtering
# ---------------------------------------------------------------------------
def temporal_mode(t, t0, bandwidth=OPO_BANDWIDTH):
    """Mode function f(t) = sqrt(gamma) exp(-gamma |t - t0|), gamma = 2 pi bandwidth."""
    gamma = 2 * np.pi * bandwidth
    return np.sqrt(gamma) * np.exp(-gamma * np.abs(t - t0))


def find_mode_center(traces) -> int:
    """Time index of maximum trace variance, averaged over the signal angles.

    ``traces`` is the output of :func:`read_state` (vacuum last).
    """
    variance = traces[:-1].var(axis=1)          # (n_angles, n_time)
    return int(np.round(np.argmax(variance, axis=1).mean()))


def compute_quadratures(traces, dt, t0_index=None, bandwidth=OPO_BANDWIDTH):
    """Project traces onto the temporal mode and normalise to the vacuum.

    Parameters
    ----------
    traces : ndarray, shape (n_angles + 1, n_traces, n_time), vacuum last.
    dt : sampling interval (s).
    t0_index : index of the mode centre. Found with :func:`find_mode_center`
        if not given.
    bandwidth : OPO bandwidth (Hz).

    Returns
    -------
    x_values : ndarray, shape (n_angles, n_traces)
        Quadratures in units where the vacuum variance is 1/2.
    """
    if t0_index is None:
        t0_index = find_mode_center(traces)
    t = np.arange(traces.shape[-1]) * dt
    mode = temporal_mode(t, t[t0_index], bandwidth)

    projected = traces @ mode * dt                # (n_angles + 1, n_traces)
    vacuum = projected[-1]
    return (projected[:-1] - vacuum.mean()) / (np.sqrt(2) * vacuum.std())


# ---------------------------------------------------------------------------
# Saving / loading quadratures
# ---------------------------------------------------------------------------
def save_quadratures(path, x_values, angles_deg=ANGLES_DEG):
    """Write quadratures to CSV with one column per LO angle."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(np.asarray(x_values).T, columns=angle_labels(angles_deg)).to_csv(path, index=False)


def load_quadratures(path):
    """Read a quadrature CSV.

    Returns
    -------
    thetas : ndarray, shape (n_angles,)  LO phases in radians (from the column names).
    x_values : ndarray, shape (n_angles, n_traces)
    """
    df = pd.read_csv(path)
    thetas = np.deg2rad(df.columns.astype(float).to_numpy())
    return thetas, df.to_numpy().T


def process_raw_data(raw_dir, out_dir, angles_deg=ANGLES_DEG):
    """Convert a tree ``raw_dir/<date>/<state>/*.trc`` to ``out_dir/<date>/<state>.csv``."""
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    for date_dir in natsorted(d for d in raw_dir.iterdir() if d.is_dir()):
        state_dirs = natsorted(d for d in date_dir.iterdir()
                               if d.is_dir() and ("cat" in d.name or "tora" in d.name))
        for state_dir in tqdm(state_dirs, desc=date_dir.name):
            traces, dt = read_state(state_dir, angles_deg)
            x_values = compute_quadratures(traces, dt)
            save_quadratures(out_dir / date_dir.name / f"{state_dir.name}.csv", x_values, angles_deg)


def main():
    parser = argparse.ArgumentParser(description="Convert raw LeCroy homodyne data to quadrature CSVs.")
    parser.add_argument("raw_dir", help="folder containing <date>/<state>/ raw data, e.g. data/data-tora")
    parser.add_argument("out_dir", help="output folder, e.g. data/dataframes")
    args = parser.parse_args()
    process_raw_data(args.raw_dir, args.out_dir)


if __name__ == "__main__":
    main()
