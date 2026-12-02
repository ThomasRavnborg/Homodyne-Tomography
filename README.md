# Homodyne Tomography

Reconstruct density matrices and Wigner functions from raw homodyne tomography data.

This repository started as a project in the DTU course 10387: Scientific Computing in Quantum Information Science.

Authors: Thomas Borup Ravnborg and Jan Scarabelli Calopa

## What is homodyne tomography?

Homodyne tomography reconstructs quantum states of light by measuring field quadratures $X_\theta$ at different local oscillator (LO) phases $\theta$ with a balanced homodyne detector. From these measurements one recovers the Wigner function $W(x,p)$ and the density matrix $\rho$, which makes it a key tool for verifying the preparation of nonclassical states in quantum optics.

<img src="images/HomodyneTomography.png" alt="Homodyne Tomography" height="250"/><img src="images/HomodyneDetector.png" alt="Homodyne Detector" height="250"/>

The data come from the experiment in *Optical Continuous-Variable Qubit* (see `references/`). There, superpositions of squeezed vacuum and squeezed single-photon states were prepared by photon subtraction and measured at 12 LO phases. The notebook reproduces the reported Wigner functions and compares two reconstruction methods: iterative Maximum-Likelihood Estimation (iMLE) and Bayesian Mean Estimation (BME).

## Repository layout

```
main.ipynb          Demonstration of the full pipeline (start here)
homodyne/           The Python package
  preprocessing.py    raw LeCroy traces -> calibrated quadratures, CSV I/O
  lecroy.py           reader for LeCroy oscilloscope files
  fock.py             quadrature eigenstates, binning, likelihood
  mle.py              iterative maximum-likelihood reconstruction
  bme.py              Bayesian mean estimation (Metropolis-Hastings)
  wigner.py           density matrix <-> Wigner function
  benchmark.py        scan of Fock cutoff / number of bins
  plotting.py         figures used in the notebook
tests/              pytest tests
data/dataframes/    processed quadratures, one CSV per <date>/<state>
images/, references/
```

## Installation

The project uses [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/ThomasRavnborg/Homodyne-Tomography.git
cd Homodyne-Tomography
uv sync                # creates .venv with the package and Jupyter
uv run jupyter lab main.ipynb
```

With plain pip you can instead run `pip install -e .` (add `jupyterlab` and `qutip` for the notebook and tests).

## Usage

```python
import numpy as np
import homodyne as hd

# Quadratures (one column per LO angle) -> density matrix
thetas, x = hd.load_quadratures("data/dataframes/091027/cat2.csv")
mle = hd.reconstruct_mle(thetas, x, N=15, num_bins=400)
bme = hd.reconstruct_bme(thetas, x, N=10, num_bins=400, n_steps=5000)

# Density matrix -> Wigner function, indexed W[p, x]
xvec = np.linspace(-4, 4, 200)
W = hd.rho_to_wigner(mle.rho, xvec)
```

### Starting from raw data

The processed quadratures for every state are included in `data/dataframes/`. To regenerate them from the raw oscilloscope files, download `data-tora.zip` from [Dropbox](https://www.dropbox.com/scl/fi/0cb9i9vx9w0b1lpro8wpq/data-tora.zip?rlkey=nkouczz7r9ylnmkd3n639z7kt&dl=0), unzip it to `data/data-tora/`, and run

```bash
uv run python -m homodyne.preprocessing data/data-tora data/dataframes
```

or, for a single state in Python:

```python
traces, dt = hd.read_state("data/data-tora/091027/cat2")  # (13, n_traces, n_time), vacuum last
x = hd.compute_quadratures(traces, dt)                     # (12, n_traces)
```

## Tests

```bash
uv run pytest
```
