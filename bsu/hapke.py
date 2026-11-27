"""Hapke radiative-transfer helpers: reflectance <-> single-scattering albedo (SSA).

Linear unmixing is a poor model for intimate (particulate) mixtures because of
multiple scattering. Hapke's model maps reflectance ``r`` to single-scattering
albedo ``w``, which mixes approximately linearly. Three variants are used:

* **H1** – isotropic scattering, closed-form inversion
  (Mustard & Pieters, 1989): :func:`reflectance_to_ssa`.
* **H2** – Legendre (two-term) phase function, numerical inversion:
  :func:`invert_ssa` with ``phase="legendre"``.
* **H3** – double Henyey-Greenstein phase function, numerical inversion:
  :func:`invert_ssa` with ``phase="double_hg"``.

Angles are in degrees. ``incidence`` is the illumination zenith angle ``i`` and
``emission`` the viewing zenith angle ``e``; the phase angle is ``i - e`` (in
plane). The thesis measurements use ``i = 45``, ``e = 0``.

All functions accept NumPy arrays, pandas Series or DataFrames and return the
same type (index and columns preserved).

References
----------
Hapke, B. (2012). *Theory of Reflectance and Emittance Spectroscopy* (2nd ed.).
Mustard, J. F. & Pieters, C. M. (1989). Photometric phase functions of common
geologic minerals and applications to quantitative analysis of mineral mixture
reflectance spectra. *JGR*, 94(B10), 13619–13634.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = [
    "h_function",
    "legendre_phase",
    "double_hg_phase",
    "reflectance_to_ssa",
    "ssa_to_reflectance",
    "invert_ssa",
]


def _wrap(like, values):
    if isinstance(like, pd.DataFrame):
        return pd.DataFrame(values, index=like.index, columns=like.columns)
    if isinstance(like, pd.Series):
        return pd.Series(values, index=like.index, name=like.name)
    return values


def h_function(x, w):
    """Chandrasekhar H-function, Hapke's (2002) second-order approximation."""
    w = np.asarray(w, dtype=float)
    gamma = np.sqrt(1.0 - w)
    r0 = (1.0 - gamma) / (1.0 + gamma)
    return 1.0 / (1.0 - w * x * (r0 + (1.0 - 2.0 * r0 * x) / 2.0 * np.log((1.0 + x) / x)))


def legendre_phase(g, b: float = -0.4, c: float = 0.25):
    """Two-term Legendre phase function ``1 + b cos g + c (1.5 cos^2 g - 0.5)``; ``g`` in degrees."""
    cg = np.cos(np.radians(g))
    return 1.0 + b * cg + c * (1.5 * cg**2 - 0.5)


def double_hg_phase(g, b: float = 0.23, c: float = -0.1):
    """Double Henyey-Greenstein phase function with asymmetry ``b`` and partition ``c``; ``g`` in degrees."""
    cg = np.cos(np.radians(g))
    back = (1.0 - b**2) / (1.0 + 2.0 * b * cg + b**2) ** 1.5
    fwd = (1.0 - b**2) / (1.0 - 2.0 * b * cg + b**2) ** 1.5
    return (1.0 + c) / 2.0 * back + (1.0 - c) / 2.0 * fwd


_PHASES = {
    "isotropic": lambda g, b, c: np.ones_like(np.asarray(g, dtype=float)),
    "legendre": legendre_phase,
    "double_hg": double_hg_phase,
}

#: Phase-function parameters used in the thesis for the H2 and H3 models.
THESIS_PHASE_PARAMS = {"legendre": (-0.4, 0.25), "double_hg": (0.23, -0.1)}


def reflectance_to_ssa(r, incidence: float = 45.0, emission: float = 0.0):
    """Closed-form SSA from reflectance for isotropic scatterers (the **H1** model)."""
    rv = np.asarray(r, dtype=float)
    mu0 = np.cos(np.radians(incidence))
    mu = np.cos(np.radians(emission))
    s = mu0 + mu
    p = 1.0 + 4.0 * mu * mu0 * rv
    w = 1.0 - ((np.sqrt(s**2 * rv**2 + p * (1.0 - rv)) - s * rv) / p) ** 2
    return _wrap(r, w)


def ssa_to_reflectance(w, incidence: float = 45.0, emission: float = 0.0,
                       phase: str = "legendre", b: float | None = None, c: float | None = None):
    """Forward Hapke model: reflectance relative to a perfect isotropic white reference.

    ``r = w (p(g) + H(mu, w) H(mu0, w) - 1) / (H(mu, 1) H(mu0, 1))``
    """
    b, c = _phase_params(phase, b, c)
    wv = np.asarray(w, dtype=float)
    mu0 = np.cos(np.radians(incidence))
    mu = np.cos(np.radians(emission))
    pg = _PHASES[phase](incidence - emission, b, c)
    norm = h_function(mu, 1.0) * h_function(mu0, 1.0)
    r = wv * (pg + h_function(mu, wv) * h_function(mu0, wv) - 1.0) / norm
    return _wrap(w, r)


def invert_ssa(r, incidence: float = 45.0, emission: float = 0.0,
               phase: str = "legendre", b: float | None = None, c: float | None = None,
               tol: float = 1e-12, max_iter: int = 200):
    """Numerical SSA from reflectance for a given phase function (**H2** / **H3**).

    The forward model is monotonic in ``w`` on ``[0, 1]``, so a vectorised
    bisection finds the exact root for every element at once. (The thesis
    used ``scipy.optimize.minimize``; bisection gives the same answer to
    within the optimiser's tolerance and is much faster.) Reflectances above
    the model's maximum return ``w = 1``.
    """
    b, c = _phase_params(phase, b, c)
    rv = np.asarray(r, dtype=float)
    lo = np.zeros_like(rv)
    hi = np.ones_like(rv)
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        too_low = ssa_to_reflectance(mid, incidence, emission, phase, b, c) < rv
        lo = np.where(too_low, mid, lo)
        hi = np.where(too_low, hi, mid)
        if np.max(hi - lo) < tol:
            break
    return _wrap(r, 0.5 * (lo + hi))


def _phase_params(phase, b, c):
    if phase not in _PHASES:
        raise ValueError(f"phase must be one of {sorted(_PHASES)}, got {phase!r}")
    default = THESIS_PHASE_PARAMS.get(phase, (0.0, 0.0))
    return (default[0] if b is None else b, default[1] if c is None else c)
