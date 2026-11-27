"""Spectral pre-processing used before unmixing.

Every function takes a DataFrame with wavelengths as the index and one
spectrum per column, and returns a DataFrame of the same shape.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from scipy.spatial import ConvexHull

__all__ = ["continuum_removal", "unit_normalize", "first_derivative", "savgol_derivative"]


def _upper_hull(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Upper convex hull of a spectrum, linearly interpolated onto ``x``."""
    vertices = ConvexHull(np.column_stack([x, y])).vertices[::-1]
    idx = np.roll(vertices, -vertices.argmin())
    idx = idx[: idx.argmax() + 1]
    return np.interp(x, x[idx], y[idx])


def continuum_removal(df: pd.DataFrame, method: str = "div") -> pd.DataFrame:
    """Convex-hull continuum removal.

    ``method="div"`` returns ``spectrum / hull``; ``method="sub"`` returns
    ``1 + (spectrum - hull)``.
    """
    if method not in {"div", "sub"}:
        raise ValueError("method must be 'div' or 'sub'")
    x = df.index.to_numpy(dtype=float)
    out = {}
    for col in df.columns:
        y = df[col].to_numpy(dtype=float)
        hull = _upper_hull(x, y)
        out[col] = y / hull if method == "div" else 1.0 + (y - hull)
    return pd.DataFrame(out, index=df.index)


def unit_normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Scale every spectrum to unit Euclidean norm (removes overall brightness)."""
    return df / np.linalg.norm(df.to_numpy(dtype=float), axis=0)


def first_derivative(df: pd.DataFrame) -> pd.DataFrame:
    """First derivative per band with :func:`numpy.gradient` (unit band spacing)."""
    return pd.DataFrame(np.gradient(df.to_numpy(dtype=float), axis=0), index=df.index, columns=df.columns)


def savgol_derivative(df: pd.DataFrame, window: int = 11, polyorder: int = 2, deriv: int = 1) -> pd.DataFrame:
    """Savitzky-Golay smoothed derivative."""
    values = savgol_filter(df.to_numpy(dtype=float), window, polyorder, deriv=deriv, axis=0)
    return pd.DataFrame(values, index=df.index, columns=df.columns)
