import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize

import bsu
from bsu import hapke, preprocessing, synthetic


@pytest.fixture(scope="module")
def endmembers():
    rng = np.random.default_rng(0)
    x = np.linspace(0, 1, 60)
    E = np.column_stack([0.6 + 0.2 * np.sin(2 * np.pi * x * f) for f in (1, 2, 3)])
    return E + rng.normal(0, 0.01, E.shape)


# ---------------------------------------------------------------- Hapke ----
def test_h1_closed_form_known_value():
    # perfect white reference (r = 1) has w = 1; dark surface has w close to 0
    assert hapke.reflectance_to_ssa(np.array([1.0]))[0] == pytest.approx(1.0)
    assert hapke.reflectance_to_ssa(np.array([1e-6]))[0] < 1e-4


@pytest.mark.parametrize("phase", ["isotropic", "legendre", "double_hg"])
def test_numeric_inversion_round_trip(phase):
    w = np.linspace(0.05, 0.995, 40)
    r = hapke.ssa_to_reflectance(w, phase=phase)
    assert np.allclose(hapke.invert_ssa(r, phase=phase), w, atol=1e-9)


def test_hapke_preserves_dataframe():
    df = pd.DataFrame({"a": [0.5, 0.6], "b": [0.7, 0.8]}, index=[2000, 2001])
    out = hapke.reflectance_to_ssa(df)
    assert isinstance(out, pd.DataFrame) and list(out.columns) == ["a", "b"]
    assert out.index.equals(df.index)


# ---------------------------------------------------------------- FCLS -----
def test_fcls_recovers_noise_free_mixture(endmembers):
    a = np.array([0.2, 0.5, 0.3])
    est = bsu.fcls(endmembers, endmembers @ a)[0]
    assert np.allclose(est, a, atol=1e-5)


def test_fcls_matches_constrained_optimizer(endmembers):
    rng = np.random.default_rng(1)
    Y, _ = synthetic.random_mixtures(endmembers, 10, 0.02, rng=rng)
    est = bsu.fcls(endmembers, Y)
    for i in range(Y.shape[1]):
        y = Y[:, i]
        ref = minimize(lambda a: np.sum((endmembers @ a - y) ** 2), np.ones(3) / 3,
                       bounds=[(0, 1)] * 3, constraints={"type": "eq", "fun": lambda a: a.sum() - 1},
                       method="SLSQP", options={"ftol": 1e-15}).x
        assert np.allclose(est[i], ref, atol=1e-4)
    assert np.allclose(est.sum(axis=1), 1, atol=1e-5)
    assert (est >= 0).all()


# ---------------------------------------------------------- preprocessing --
def test_continuum_removal_bounded():
    x = np.linspace(2000, 2450, 200)
    y = 0.8 - 0.2 * np.exp(-((x - 2200) / 20) ** 2)
    out = preprocessing.continuum_removal(pd.DataFrame({"s": y}, index=x))["s"]
    assert out.max() <= 1 + 1e-12
    assert out.iloc[0] == pytest.approx(1) and out.iloc[-1] == pytest.approx(1)
    assert out.min() == pytest.approx(0.75, abs=1e-3)


def test_unit_normalize():
    df = pd.DataFrame({"a": [3.0, 4.0]})
    assert np.allclose(preprocessing.unit_normalize(df)["a"], [0.6, 0.8])


# --------------------------------------------------------------- sampler ---
def test_sampler_shapes_and_reproducibility(endmembers):
    y = synthetic.linear_mixture(endmembers, [0.2, 0.5, 0.3], 0.005, rng=2)
    kw = dict(n_iter=5000, burn_in=1000, thin=2, abundance_step=1000, beta_step=1.0)
    r1 = bsu.unmix(endmembers, y, n_chains=2, seed=5, **kw)
    r2 = bsu.unmix(endmembers, y, n_chains=2, seed=5, **kw)
    assert r1.samples.shape == (1, 2, 2000, 5)
    assert np.array_equal(r1.samples, r2.samples)
    a = r1.pooled(0)[:, :3]
    assert np.allclose(a.sum(axis=1), 1)
    assert (a >= 0).all()


def test_sampler_recovers_abundances_and_noise(endmembers):
    a_true = np.array([0.2, 0.5, 0.3])
    sd = 0.01
    y = synthetic.linear_mixture(endmembers, a_true, sd, rng=3)
    r = bsu.unmix(endmembers, y, n_chains=2, n_iter=40_000, burn_in=10_000,
                  abundance_step=500, beta_step=1.0, beta_bounds=(1e-7, 1e-1), seed=1)
    med = r.median().iloc[0]
    assert np.allclose(med[r.endmember_names].to_numpy(), a_true, atol=0.05)
    assert 0.5 * sd**2 < med["sigma2"] < 2.0 * sd**2


def test_variance_floor_respected(endmembers):
    y = synthetic.linear_mixture(endmembers, [0.2, 0.5, 0.3], 0.001, rng=4)
    r = bsu.unmix(endmembers, y, n_iter=20_000, burn_in=2000, variance_floor=1e-4, seed=0)
    assert (r.pooled(0)[:, 3] >= 1e-4).all()


def test_noise_block_targets_correct_posterior():
    """Compare the sampler's sigma2 marginal with brute-force numerical integration.

    With very few bands the likelihood is weak and the prior matters, so an
    error in the noise-block acceptance ratio (e.g. counting the half-Cauchy
    prior twice) shows up as a clear shift of the posterior.
    """
    E = np.array([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]])
    y = np.array([0.35, 0.65, 0.48])
    bmin, bmax = 1e-3, 1.0

    # grid posterior over (a1, log sigma2, log beta)
    a1 = np.linspace(1e-4, 1 - 1e-4, 201)
    ls2 = np.linspace(np.log(1e-6), np.log(50.0), 400)
    lb = np.linspace(np.log(bmin), np.log(bmax), 200)
    A, S, B = np.meshgrid(a1, ls2, lb, indexing="ij")
    s2, beta = np.exp(S), np.exp(B)
    resid = y[None, None, None, :] - (A[..., None] * E[:, 0] + (1 - A[..., None]) * E[:, 1])
    loglik = -1.5 * np.log(2 * np.pi * s2) - 0.5 * np.sum(resid**2, axis=-1) / s2
    loghc = np.log(2 / (np.pi * beta)) - np.log1p((s2 / beta) ** 2)
    # densities in (a1, log s2, log beta): Jacobians s2 and beta; Jeffreys 1/beta cancels beta
    logp = loglik + loghc + S
    p = np.exp(logp - logp.max())
    marg = p.sum(axis=(0, 2))
    cdf = np.cumsum(marg) / marg.sum()
    grid_median = np.exp(np.interp(0.5, cdf, ls2))

    r = bsu.unmix(E, y, n_chains=4, n_iter=400_000, burn_in=20_000, thin=4,
                  abundance_step=20, beta_step=1.0, beta_bounds=(bmin, bmax), seed=11)
    mcmc_median = np.median(r.pooled(0)[:, 2])
    assert mcmc_median == pytest.approx(grid_median, rel=0.1)
