"""Fully constrained least squares (FCLS) unmixing, the deterministic baseline.

Solves, for every spectrum ``y``::

    min_a ||E a - y||^2   subject to   a >= 0,  sum(a) = 1

using the augmented non-negative least squares formulation of Heinz & Chang
(2001): the sum-to-one constraint is appended as an extra, heavily weighted
row and the problem is solved with :func:`scipy.optimize.nnls`.

Heinz, D. C. & Chang, C.-I. (2001). Fully constrained least squares linear
spectral mixture analysis method for material quantification in hyperspectral
imagery. *IEEE TGRS*, 39(3), 529–545.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import nnls

__all__ = ["fcls"]


def fcls(E, Y, delta: float | None = None):
    """FCLS abundances.

    Parameters
    ----------
    E
        Endmembers ``(n_bands, n_endmembers)``; array or DataFrame.
    Y
        Spectra ``(n_bands,)`` or ``(n_bands, n_spectra)``; array or DataFrame.
    delta
        Weight of the data rows relative to the sum-to-one row. Small values
        enforce the sum-to-one constraint more tightly. The default is
        ``1e-3 / max|E|``.

    Returns
    -------
    ndarray ``(n_spectra, n_endmembers)``, or a DataFrame indexed by the
    spectrum names when ``Y`` is a DataFrame.
    """
    em_names = list(E.columns) if isinstance(E, pd.DataFrame) else None
    sp_names = list(Y.columns) if isinstance(Y, pd.DataFrame) else None
    E = np.asarray(E, dtype=float)
    Y = np.asarray(Y, dtype=float)
    if Y.ndim == 1:
        Y = Y[:, None]
    if delta is None:
        delta = 1e-3 / np.abs(E).max()
    k = E.shape[1]
    A = np.vstack([delta * E, np.ones((1, k))])
    out = np.empty((Y.shape[1], k))
    for i in range(Y.shape[1]):
        b = np.concatenate([delta * Y[:, i], [1.0]])
        out[i] = nnls(A, b, maxiter=50 * k)[0]
    if sp_names is not None:
        return pd.DataFrame(out, index=sp_names, columns=em_names or range(k))
    return out
