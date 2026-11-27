# Bayesian spectral unmixing with Hapke's model

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Estimate mineral abundances from reflectance spectra **with uncertainty**.
Instead of one abundance vector per spectrum, Bayesian spectral unmixing (BSU)
returns the posterior distribution of the abundances and of the noise level,
sampled with a Metropolis-within-Gibbs MCMC. Spectra are first converted to
single-scattering albedo with Hapke's model, which mixes close to linearly in
intimate (particulate) mixtures such as rock surfaces and powders.

This is the code of my MSc thesis at ITC, University of Twente, *Bayesian
approach on hyperspectral unmixing of sandstone rock using Hapke's model*
(2024), and of the blog post
[Bayesian Spectral Unmixing for Mineral Quantification](https://nasirlukman.github.io/blog/2024/bayes-unmixing/).

## Installation

```bash
git clone https://github.com/nasirlukman/bayesian-spectral-unmixing.git
cd bayesian-spectral-unmixing
pip install -e ".[scripts]"      # or: conda env create -f environment.yml
pytest                           # optional
```

## Usage

```python
import bsu
from bsu import hapke

# E: endmember reflectance (bands x endmembers), Y: spectra to unmix (bands x spectra),
# as NumPy arrays or pandas DataFrames
E_ssa = hapke.reflectance_to_ssa(E, incidence=45, emission=0)
Y_ssa = hapke.reflectance_to_ssa(Y, incidence=45, emission=0)

result = bsu.unmix(E_ssa, Y_ssa, n_chains=4, n_iter=100_000, burn_in=10_000,
                   abundance_step=1000, variance_floor=5e-6, beta_bounds=(1e-7, 1e-3))

result.abundances()       # posterior median per spectrum
result.interval(5, 95)    # 90 % credible interval
result.summary()          # median, P5 and P95 of every parameter
bsu.fcls(E_ssa, Y_ssa)    # fully constrained least squares baseline
```

## The model

For a spectrum `y` and endmember matrix `E`:

```
y      ~ Normal(E a, sigma2 I)
a      ~ Dirichlet(alpha)                      # abundances: non-negative, sum to one
sigma2 ~ HalfCauchy(loc = variance_floor, scale = beta)
beta   ~ Jeffreys (p ∝ 1/beta) on beta_bounds
```

- `variance_floor` sets a minimum noise variance and encodes known model
  error; the thesis used `(0.06 × data range)²`.
- `alpha` defaults to ones, a flat prior on the simplex. Values below one
  favour sparse mixtures.
- Each iteration updates either the abundances (Dirichlet random-walk
  proposal) or the noise `(beta, sigma2)` (log-normal walk on `beta`, with
  `sigma2` drawn from its conditional prior).
- The loop is compiled with Numba, so 10^5 iterations on a few hundred bands
  take a fraction of a second.

## Scripts

The thesis experiments, one script each. Run them from the repository root,
e.g. `python scripts/05_powder_unmixing.py`. Each prints its tables and writes
CSV files and figures to `outputs/<script name>/` (set `BSU_OUTPUT_DIR` to
change the location).

| Script | What it does |
|---|---|
| `01_powder_spectra.py` | Replicate measurements, repeatability, reflectance → SSA |
| `02_synthetic_mixtures.py` | FCLS vs BSU on computer-generated mixtures of USGS spectra, noise levels, credible-interval coverage |
| `03_mixing_models.py` | Linear reflectance vs Hapke H1/H2/H3: which reproduces the measured mixtures? |
| `04_spectral_processing.py` | Effect of continuum removal, derivatives and normalisation on the mixing model |
| `05_powder_unmixing.py` | FCLS vs BSU on the powder mixtures, flat and sparse priors, with pre-processing |
| `06_core_mean_spectrum.py` | The sandstone core example from the blog post |

The input data are not included. [data/README.md](data/README.md) lists the
files and formats the scripts expect.

## Package

```
bsu/
  sampler.py         MCMC sampler, unmix(), BSUResult
  hapke.py           reflectance <-> single-scattering albedo (H1, H2, H3)
  fcls.py            fully constrained least squares (exact, via NNLS)
  preprocessing.py   continuum removal, derivatives, normalisation
  synthetic.py       computer-generated mixtures
  metrics.py         abundance RMSE, reconstruction error
  plotting.py        trace, corner, posterior-spectra and scatter plots
  data.py            loaders for the input files
scripts/             the thesis experiments
tests/               pytest suite (synthetic data)
```

## Changes from the thesis code

- **Noise-variance update.** The variance is proposed from its own half-Cauchy
  prior, so that density cancels in the Metropolis-Hastings ratio; the thesis
  code also kept it in the ratio, counting the prior twice. A test checks the
  corrected sampler against numerical integration.
- **Abundance proposal.** The Dirichlet proposal is now
  `Dirichlet(step · a + offset)` (`proposal_offset`, default 1). With the
  thesis's near-zero offset, an abundance close to zero could not grow again
  and chains could get stuck.
- **Initialisation.** Chains start at the noise level of their random starting
  abundances instead of a random draw that could fall below the noise floor.
- **FCLS.** `bsu.fcls` solves the constrained problem exactly. The `pysptools`
  FCLS used in the thesis stops early on SSA data: its solver's default
  tolerance is relative to an objective dominated by a large constant (all SSA
  values are close to 1), so it stops before reaching the optimum.
- **Speed.** The whole sampler loop is compiled, not only the log-densities.

## Citation

> Lukman, M. N. (2024). *Bayesian approach on hyperspectral unmixing of
> sandstone rock using Hapke's model* (MSc thesis). Faculty of Geo-Information
> Science and Earth Observation (ITC), University of Twente.
> http://essay.utwente.nl/101556/

See also [CITATION.cff](CITATION.cff).

## Related posts

- [Bayesian Spectral Unmixing for Mineral Quantification](https://nasirlukman.github.io/blog/2024/bayes-unmixing/)
- [Endmember Extraction from Hyperspectral Imagery Using N-FINDR](https://nasirlukman.github.io/blog/2024/nfindr/)

## License

[MIT](LICENSE)
