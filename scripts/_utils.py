"""Shared helpers for the analysis scripts: headless plotting and an output folder."""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})


def output_dir(script: str) -> Path:
    """``<BSU_OUTPUT_DIR or ./outputs>/<script name>``, created if needed."""
    root = Path(os.environ.get("BSU_OUTPUT_DIR", "outputs"))
    path = root / Path(script).stem
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_figure(fig, out: Path, name: str) -> None:
    fig.savefig(out / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def report(table: pd.DataFrame | pd.Series, out: Path, name: str, title: str | None = None) -> None:
    """Print a table and save it as CSV."""
    print(f"\n== {title or name} ==")
    with pd.option_context("display.width", 140, "display.max_columns", 30):
        print(table.round(4) if hasattr(table, "round") else table)
    table.to_csv(out / f"{name}.csv")
