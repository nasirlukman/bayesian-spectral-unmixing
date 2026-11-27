"""Loaders for the input data used by the scripts.

The data are not distributed with the code. Loaders read from ``<repo>/data``
or from the folder named by the ``BSU_DATA_DIR`` environment variable; the
expected files and formats are described in ``data/README.md``.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

__all__ = [
    "data_dir",
    "MINERALS",
    "USGS_SPECTRA",
    "load_usgs_endmembers",
    "load_powder_spectra",
    "load_powder_replicates",
    "load_ground_truth",
    "load_core_mean_spectrum",
]

#: Endmember order used throughout the thesis.
MINERALS = ["calcite", "quartz", "muscovite", "kaolinite"]

#: USGS splib07 spectra used as endmembers for the computer-generated mixtures.
USGS_SPECTRA = {
    "calcite": "Calcite_WS272",
    "quartz": "Quartz_HS32.3B",
    "muscovite": "Muscovite_HS146.1B",
    "kaolinite": "Kaolinite_CM9",
}

_POWDER_CODES = {"C1": "calcite", "Q1": "quartz", "M1": "muscovite", "K1": "kaolinite"}


def data_dir() -> Path:
    """``$BSU_DATA_DIR`` if set, else the ``data/`` folder of the repository."""
    env = os.environ.get("BSU_DATA_DIR")
    return Path(env) if env else Path(__file__).resolve().parents[1] / "data"


def _read(rel: str) -> pd.DataFrame:
    path = data_dir() / rel
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. The data are not distributed with the code; see data/README.md "
            "for the expected files, or point BSU_DATA_DIR to a folder that has them.")
    return pd.read_csv(path, index_col=0)


def load_usgs_endmembers(step: int = 5, all_spectra: bool = False) -> pd.DataFrame:
    """USGS splib07 reflectance of calcite, quartz, muscovite and kaolinite.

    Parameters
    ----------
    step
        Keep every ``step``-th band (the thesis used 5, giving 431 bands from
        350 to 2500 nm).
    all_spectra
        Return all 16 library spectra instead of the four used in the thesis.
    """
    df = _read("usgs_splib07_endmembers.csv")
    if not all_spectra:
        df = df[list(USGS_SPECTRA.values())]
        df.columns = list(USGS_SPECTRA)
    return df.iloc[::step]


def load_powder_spectra(kind: str = "mixtures", minerals_as_columns: bool = True) -> pd.DataFrame:
    """Mean ASD reflectance (2001–2449 nm) of the powder samples used in the thesis.

    ``kind="endmembers"`` gives the four pure powders, ``kind="mixtures"`` the
    20 mixtures (CK, QK, CM, CKM, CKMQ series).
    """
    if kind == "endmembers":
        df = _read("powder/endmembers.csv")
        if minerals_as_columns:
            df = df.rename(columns=_POWDER_CODES)
        return df
    if kind == "mixtures":
        return _read("powder/mixtures.csv")
    raise ValueError("kind must be 'endmembers' or 'mixtures'")


def load_powder_replicates(kind: str = "mixtures") -> pd.DataFrame:
    """Individual ASD measurements (350–2500 nm, ~10 per sample), columns ``<sample>_<n>``."""
    if kind not in {"endmembers", "mixtures"}:
        raise ValueError("kind must be 'endmembers' or 'mixtures'")
    return _read(f"powder/raw_{kind[:-1]}_replicates.csv")


def load_ground_truth() -> pd.DataFrame:
    """Weighed volume fractions (0–1) of the 20 powder mixtures, columns in :data:`MINERALS` order."""
    df = _read("powder/ground_truth.csv") / 100.0
    df.columns = [c.replace("_vol_pct", "") for c in df.columns]
    return df[MINERALS]


def load_core_mean_spectrum() -> tuple[pd.Series, pd.DataFrame, pd.Series]:
    """Mean spectrum of the sandstone core image with its three endmembers.

    Returns
    -------
    spectrum : Series
        Mean normalised SSA spectrum (69 bands, 2043–2424 nm).
    endmembers : DataFrame
        N-FINDR endmembers (carbonate, quartz, clay) on the same bands.
    qemscan : Series
        Reference abundances from QEMSCAN.
    """
    spectrum = _read("core/mean_spectrum.csv")["normalized_ssa"]
    endmembers = _read("core/endmembers.csv")
    qemscan = _read("core/qemscan_abundance.csv")["abundance"]
    return spectrum, endmembers, qemscan
