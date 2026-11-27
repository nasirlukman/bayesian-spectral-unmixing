"""Error metrics used in the thesis."""

from __future__ import annotations

import numpy as np

__all__ = ["abundance_rmse", "relative_reconstruction_error"]


def abundance_rmse(estimated, true, percent: bool = True) -> np.ndarray:
    """RMSE between estimated and true abundance vectors, one value per spectrum.

    Both inputs are ``(n_spectra, n_endmembers)``. With ``percent=True`` the
    result is in abundance percentage points (RMSE x 100).
    """
    est = np.atleast_2d(np.asarray(estimated, dtype=float))
    tru = np.atleast_2d(np.asarray(true, dtype=float))
    rmse = np.sqrt(np.mean((est - tru) ** 2, axis=1))
    return rmse * 100 if percent else rmse


def relative_reconstruction_error(observed, modeled, data_range: float | None = None) -> np.ndarray:
    """Spectral reconstruction error relative to the data range, in percent.

    ``RE = RMSE(observed, modeled) / (max - min) * 100`` per spectrum (column),
    where ``max - min`` is taken over all observed spectra unless
    ``data_range`` is given. The mean over spectra is the thesis's *ARE*.
    """
    obs = np.asarray(observed, dtype=float)
    mod = np.asarray(modeled, dtype=float)
    if obs.ndim == 1:
        obs, mod = obs[:, None], mod[:, None]
    rng = (obs.max() - obs.min()) if data_range is None else data_range
    return np.sqrt(np.mean((obs - mod) ** 2, axis=0)) / rng * 100
