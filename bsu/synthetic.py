"""Computer-generated (synthetic) linear mixtures."""

from __future__ import annotations

import numpy as np

__all__ = ["linear_mixture", "random_mixtures"]


def linear_mixture(E, abundances, noise_std: float = 0.0, rng=None) -> np.ndarray:
    """``E @ a`` plus i.i.d. Gaussian noise with standard deviation ``noise_std``."""
    rng = np.random.default_rng(rng)
    E = np.asarray(E, dtype=float)
    y = E @ np.asarray(abundances, dtype=float)
    return y + rng.normal(0.0, noise_std, size=y.shape) if noise_std > 0 else y


def random_mixtures(E, n_mixtures: int, noise_std: float, min_endmembers: int = 2,
                    max_endmembers: int | None = None, rng=None):
    """Random mixtures of 2 to ``k`` endmembers with flat-Dirichlet abundances.

    For each mixture a random number of endmembers (between ``min_endmembers``
    and ``max_endmembers``, inclusive) is active; the rest have zero abundance.

    Returns
    -------
    spectra : ndarray ``(n_bands, n_mixtures)``
    abundances : ndarray ``(n_mixtures, k)``
    """
    rng = np.random.default_rng(rng)
    E = np.asarray(E, dtype=float)
    k = E.shape[1]
    max_endmembers = k if max_endmembers is None else max_endmembers
    abundances = np.zeros((n_mixtures, k))
    for i in range(n_mixtures):
        m = rng.integers(min_endmembers, max_endmembers + 1)
        active = rng.choice(k, size=m, replace=False)
        abundances[i, active] = rng.dirichlet(np.ones(m))
    spectra = E @ abundances.T + rng.normal(0.0, noise_std, size=(E.shape[0], n_mixtures))
    return spectra, abundances
