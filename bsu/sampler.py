"""Metropolis-within-Gibbs sampler for Bayesian spectral unmixing (BSU).

Hierarchical model (for one observed spectrum ``y`` with ``n`` bands and an
endmember matrix ``E`` of shape ``(n, k)``)::

    y      ~ Normal(E @ a, sigma2 * I)
    a      ~ Dirichlet(alpha)                   # non-negative, sums to one
    sigma2 ~ HalfCauchy(loc=variance_floor, scale=beta)
    beta   ~ Jeffreys, p(beta) ∝ 1/beta on [beta_min, beta_max]

Each iteration updates one of two blocks, chosen with equal probability:

* **Abundances** ``a``: Dirichlet random-walk proposal
  ``a' ~ Dirichlet(step * a + offset)`` with the asymmetric proposal terms in
  the Metropolis-Hastings ratio.
* **Noise** ``(beta, sigma2)``: log-normal random walk on ``beta``, then
  ``sigma2'`` drawn from its conditional prior ``HalfCauchy(variance_floor,
  beta')``. Because ``sigma2'`` is proposed from its own prior, the half-Cauchy
  density cancels in the acceptance ratio, leaving the likelihood ratio, the
  Jeffreys prior ratio and the log-normal Jacobian ``beta' / beta``.

.. note::
   The MSc thesis version of this sampler kept the half-Cauchy density in
   the noise-block acceptance ratio. Since ``sigma2`` is also *proposed* from
   that density, it was counted twice, which pulls the ``sigma2`` posterior
   towards small values. This module implements the corrected ratio. It also
   adds a small offset to the Dirichlet proposal (the thesis used ``1e-20``),
   so that abundances close to zero can grow again instead of trapping the
   chain, and starts each chain at a data-based noise level. See "Changes
   from the thesis code" in the README.

The inner loop is compiled with Numba; one chain of 10^5 iterations on a
few hundred bands takes well under a second after the first (compiling) call.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import pandas as pd
from numba import njit

__all__ = ["BSUResult", "sample_spectrum", "unmix"]


# --------------------------------------------------------------------------- #
# Log densities (compiled)
# --------------------------------------------------------------------------- #
@njit(cache=True)
def _log_likelihood(E, a, y, sigma2):
    n = y.shape[0]
    resid = y - E @ a
    return -0.5 * n * math.log(2.0 * math.pi * sigma2) - 0.5 * np.sum(resid * resid) / sigma2


@njit(cache=True)
def _log_dirichlet(x, alpha):
    out = 0.0
    total = 0.0
    for j in range(alpha.shape[0]):
        out += (alpha[j] - 1.0) * math.log(x[j]) - math.lgamma(alpha[j])
        total += alpha[j]
    return out + math.lgamma(total)


@njit(cache=True)
def _log_jeffreys(beta, beta_min, beta_max):
    if beta <= beta_min or beta > beta_max:
        return -np.inf
    return -math.log(beta)


@njit(cache=True)
def _sample_halfcauchy(loc, scale):
    return loc + abs(np.random.standard_cauchy()) * scale


# --------------------------------------------------------------------------- #
# Single-chain sampler (compiled)
# --------------------------------------------------------------------------- #
@njit(cache=True)
def _log_dirichlet_safe(x, alpha):
    for j in range(x.shape[0]):
        if x[j] <= 0.0:
            return -np.inf
    return _log_dirichlet(x, alpha)


@njit(cache=True)
def _run_chain(E, y, a0, beta0, prior_alpha, abundance_step, proposal_offset, beta_step,
               variance_floor, beta_min, beta_max, n_iter, burn_in, thin, seed):
    if seed >= 0:
        np.random.seed(seed)
    k = E.shape[1]
    n_keep = (n_iter - burn_in + thin - 1) // thin
    trace = np.empty((n_keep, k + 2))

    a = a0.copy()
    beta = beta0
    # start sigma2 at the residual variance of the starting abundances, so a
    # chain does not begin (and linger) with a variance far below the data's
    resid0 = y - E @ a
    sigma2 = variance_floor + max(np.mean(resid0 * resid0), 1e-300)
    loglik = _log_likelihood(E, a, y, sigma2)
    logprior_a = _log_dirichlet_safe(a, prior_alpha)

    n_a = 0
    acc_a = 0
    n_v = 0
    acc_v = 0
    row = 0
    for it in range(n_iter):
        if np.random.random() < 0.5:
            # ---- abundance block -----------------------------------------
            n_a += 1
            conc_fwd = abundance_step * a + proposal_offset
            a_new = np.random.dirichlet(conc_fwd)
            ok = True
            for j in range(k):
                if not (np.isfinite(a_new[j]) and a_new[j] > 0.0):
                    ok = False
            if ok:
                conc_rev = abundance_step * a_new + proposal_offset
                loglik_new = _log_likelihood(E, a_new, y, sigma2)
                logprior_new = _log_dirichlet_safe(a_new, prior_alpha)
                log_q_fwd = _log_dirichlet_safe(a_new, conc_fwd)
                log_q_rev = _log_dirichlet_safe(a, conc_rev)
                log_r = (loglik_new + logprior_new + log_q_rev) - (loglik + logprior_a + log_q_fwd)
                if math.log(np.random.random()) < log_r:
                    a = a_new
                    loglik = loglik_new
                    logprior_a = logprior_new
                    acc_a += 1
        else:
            # ---- noise block (beta, sigma2) ------------------------------
            n_v += 1
            log_beta_new = np.random.normal(math.log(beta), beta_step)
            beta_new = math.exp(log_beta_new)
            lj_new = _log_jeffreys(beta_new, beta_min, beta_max)
            if np.isfinite(lj_new):
                sigma2_new = _sample_halfcauchy(variance_floor, beta_new)
                if sigma2_new > 0.0:
                    loglik_new = _log_likelihood(E, a, y, sigma2_new)
                    # HalfCauchy(sigma2 | beta) cancels with the proposal density.
                    log_r = (loglik_new + lj_new - loglik - _log_jeffreys(beta, beta_min, beta_max)
                             + log_beta_new - math.log(beta))
                    if math.log(np.random.random()) < log_r:
                        beta = beta_new
                        sigma2 = sigma2_new
                        loglik = loglik_new
                        acc_v += 1
        if it >= burn_in and (it - burn_in) % thin == 0:
            for j in range(k):
                trace[row, j] = a[j]
            trace[row, k] = sigma2
            trace[row, k + 1] = beta
            row += 1

    acc = np.array([acc_a / max(n_a, 1), acc_v / max(n_v, 1)])
    return trace, acc


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def sample_spectrum(
    E: np.ndarray,
    y: np.ndarray,
    *,
    n_iter: int = 100_000,
    burn_in: int = 0,
    thin: int = 1,
    abundance_step: float = 1000.0,
    proposal_offset: float = 1.0,
    beta_step: float = 1.0,
    variance_floor: float = 0.0,
    beta_bounds: tuple[float, float] = (1e-8, 1e-2),
    prior_alpha: Sequence[float] | None = None,
    init_abundance: Sequence[float] | None = None,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run one MCMC chain for a single spectrum.

    Parameters
    ----------
    E
        Endmember matrix, shape ``(n_bands, n_endmembers)``.
    y
        Observed spectrum, shape ``(n_bands,)``.
    n_iter, burn_in, thin
        Total iterations, iterations discarded at the start, and keep-every-n.
    abundance_step
        Concentration multiplier of the Dirichlet proposal
        ``a' ~ Dirichlet(abundance_step * a + proposal_offset)``. Larger values
        give smaller moves; tune for an abundance acceptance rate of roughly
        0.2-0.5.
    proposal_offset
        Constant added to the proposal concentration. It keeps a component that
        is close to zero able to grow again; with an offset of (almost) zero, as
        in the thesis, a zero abundance is effectively absorbing and chains can
        get stuck on a face of the simplex.
    beta_step
        Standard deviation of the log-normal random walk on ``beta``.
    variance_floor
        Location of the half-Cauchy prior on ``sigma2``, i.e. the minimum noise
        variance. Use it to encode known model error (the thesis used
        ``(0.06 * data_range) ** 2`` for the powder mixtures).
    beta_bounds
        Support ``(beta_min, beta_max]`` of the Jeffreys prior on ``beta``.
    prior_alpha
        Dirichlet prior concentration. Defaults to ones (uniform on the simplex).
    init_abundance
        Starting abundances. Defaults to a draw from a flat Dirichlet.
    seed
        Seed for the compiled random generator (``None`` = not reseeded).

    Returns
    -------
    trace : ndarray, shape ``(n_kept, n_endmembers + 2)``
        Columns are the abundances, ``sigma2`` and ``beta``.
    acceptance : ndarray, shape ``(2,)``
        Acceptance rates of the abundance and noise blocks.
    """
    E = np.ascontiguousarray(E, dtype=np.float64)
    y = np.ascontiguousarray(np.asarray(y, dtype=np.float64).ravel())
    if E.ndim != 2 or E.shape[0] != y.shape[0]:
        raise ValueError(f"E must be (n_bands, k) and y (n_bands,), got {E.shape} and {y.shape}")
    if burn_in >= n_iter:
        raise ValueError("burn_in must be smaller than n_iter")
    k = E.shape[1]
    beta_min, beta_max = map(float, beta_bounds)
    if not 0 <= beta_min < beta_max:
        raise ValueError("beta_bounds must satisfy 0 <= beta_min < beta_max")

    rng = np.random.default_rng(seed)
    alpha = np.ones(k) if prior_alpha is None else np.asarray(prior_alpha, dtype=np.float64)
    a0 = rng.dirichlet(np.ones(k)) if init_abundance is None else np.asarray(init_abundance, dtype=np.float64)
    # start beta at the scale of the residual variance (clipped to the prior support)
    v0 = float(np.mean((y - E @ a0) ** 2))
    beta0 = float(np.clip(v0, beta_min + 1e-12 * (beta_max - beta_min), beta_max))

    if proposal_offset <= 0:
        raise ValueError("proposal_offset must be positive")
    return _run_chain(E, y, a0, beta0, alpha, float(abundance_step), float(proposal_offset),
                      float(beta_step), float(variance_floor), beta_min, beta_max,
                      int(n_iter), int(burn_in), int(thin),
                      -1 if seed is None else int(seed) % (2**31))


@dataclass
class BSUResult:
    """Posterior samples for a set of spectra.

    Attributes
    ----------
    samples : ndarray, shape ``(n_spectra, n_chains, n_kept, n_endmembers + 2)``
        Columns of the last axis: abundances, ``sigma2``, ``beta``.
    acceptance : ndarray, shape ``(n_spectra, n_chains, 2)``
    endmember_names : list of str
    spectrum_names : list of str
    """

    samples: np.ndarray
    acceptance: np.ndarray
    endmember_names: list[str]
    spectrum_names: list[str]
    settings: dict = field(default_factory=dict)

    @property
    def n_endmembers(self) -> int:
        return len(self.endmember_names)

    @property
    def parameter_names(self) -> list[str]:
        return [*self.endmember_names, "sigma2", "beta"]

    def pooled(self, spectrum: int | str | None = None) -> np.ndarray:
        """Samples with chains merged: ``(n_spectra, n_chains*n_kept, p)`` or one spectrum."""
        s = self.samples.reshape(self.samples.shape[0], -1, self.samples.shape[-1])
        if spectrum is None:
            return s
        idx = self.spectrum_names.index(spectrum) if isinstance(spectrum, str) else spectrum
        return s[idx]

    def abundance_samples(self, spectrum: int | str) -> np.ndarray:
        return self.pooled(spectrum)[:, : self.n_endmembers]

    def median(self) -> pd.DataFrame:
        """Posterior median of every parameter, one row per spectrum."""
        return pd.DataFrame(np.median(self.pooled(), axis=1),
                            index=self.spectrum_names, columns=self.parameter_names)

    def mean(self) -> pd.DataFrame:
        return pd.DataFrame(self.pooled().mean(axis=1),
                            index=self.spectrum_names, columns=self.parameter_names)

    def interval(self, lower: float = 5, upper: float = 95) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Lower and upper percentiles (default: 90 % credible interval)."""
        s = self.pooled()
        lo = pd.DataFrame(np.percentile(s, lower, axis=1), index=self.spectrum_names, columns=self.parameter_names)
        hi = pd.DataFrame(np.percentile(s, upper, axis=1), index=self.spectrum_names, columns=self.parameter_names)
        return lo, hi

    def abundances(self, estimator: str = "median") -> pd.DataFrame:
        """Point estimate of the abundances (``'median'`` or ``'mean'``)."""
        est = self.median() if estimator == "median" else self.mean()
        return est[self.endmember_names]

    def summary(self, lower: float = 5, upper: float = 95) -> pd.DataFrame:
        """Long table with median and credible interval per spectrum and parameter."""
        med = self.median().stack().rename("median")
        lo, hi = self.interval(lower, upper)
        out = pd.concat([med, lo.stack().rename(f"p{lower:g}"), hi.stack().rename(f"p{upper:g}")], axis=1)
        out.index.names = ["spectrum", "parameter"]
        return out

    def posterior_spectra(self, E: np.ndarray, spectrum: int | str) -> np.ndarray:
        """Modelled spectra ``E @ a`` for every posterior draw, shape ``(n_bands, n_draws)``."""
        return np.asarray(E) @ self.abundance_samples(spectrum).T


def unmix(
    E,
    Y,
    *,
    n_chains: int = 1,
    seed: int | None = 0,
    progress: bool = False,
    **kwargs,
) -> BSUResult:
    """Bayesian unmixing of one or more spectra.

    Parameters
    ----------
    E
        Endmembers, ``(n_bands, n_endmembers)`` array or DataFrame (columns are
        used as endmember names).
    Y
        Observed spectra, ``(n_bands,)`` or ``(n_bands, n_spectra)`` array or
        DataFrame (columns are used as spectrum names).
    n_chains
        Independent chains per spectrum.
    seed
        Base seed; chain ``c`` of spectrum ``i`` uses ``seed + 1000 * i + c``.
    **kwargs
        Passed to :func:`sample_spectrum` (``n_iter``, ``burn_in``, ``thin``,
        ``abundance_step``, ``beta_step``, ``variance_floor``, ``beta_bounds`` ...).
    """
    em_names = [str(c) for c in E.columns] if isinstance(E, pd.DataFrame) else None
    if isinstance(Y, pd.Series):
        Y = Y.to_frame()
    sp_names = [str(c) for c in Y.columns] if isinstance(Y, pd.DataFrame) else None
    E = np.asarray(E, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    if Y.ndim == 1:
        Y = Y[:, None]
    n_spec = Y.shape[1]
    em_names = em_names or [f"em{j}" for j in range(E.shape[1])]
    sp_names = sp_names or [f"spectrum{i}" for i in range(n_spec)]

    traces, accs = [], []
    iterator = range(n_spec)
    if progress:
        try:
            from tqdm.auto import tqdm
            iterator = tqdm(iterator, desc="BSU")
        except ImportError:  # pragma: no cover
            pass
    for i in iterator:
        ch_t, ch_a = [], []
        for c in range(n_chains):
            s = None if seed is None else seed + 1000 * i + c
            t, a = sample_spectrum(E, Y[:, i], seed=s, **kwargs)
            ch_t.append(t)
            ch_a.append(a)
        traces.append(np.stack(ch_t))
        accs.append(np.stack(ch_a))
    return BSUResult(np.stack(traces), np.stack(accs), em_names, sp_names,
                     settings=dict(n_chains=n_chains, seed=seed, **kwargs))
