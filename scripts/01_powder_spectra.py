"""Powder mineral spectra: replicate measurements, averaging and reflectance -> SSA.

Loads the individual ASD measurements of the pure powders and the mixtures,
reports how repeatable they are, compares the averaged spectra with the plain
replicate means, and converts the endmembers to single-scattering albedo with
Hapke's model (H1).

Run from the repository root:  python scripts/01_powder_spectra.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _utils import output_dir, report, save_figure
from bsu import data, hapke

CODES = {"C1": "Calcite", "Q1": "Quartz", "M1": "Muscovite", "K1": "Kaolinite"}


def sample_of(df: pd.DataFrame) -> pd.Index:
    """Sample code of each replicate column (``CK1_3`` -> ``CK1``)."""
    return df.columns.str.rsplit("_", n=1).str[0]


def main():
    out = output_dir(__file__)
    rep_em = data.load_powder_replicates("endmembers")
    rep_mix = data.load_powder_replicates("mixtures")
    replicates = pd.concat([rep_em, rep_mix], axis=1)

    # number of measurements per sample
    counts = sample_of(replicates).value_counts(sort=False).rename("n_measurements")
    report(counts, out, "measurements_per_sample", "Measurements per sample")

    # replicate spectra of the pure powders, 2000-2450 nm
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), sharey=True)
    for ax, (code, name) in zip(axes, CODES.items()):
        cols = rep_em.columns[sample_of(rep_em) == code]
        ax.plot(rep_em.loc[2000:2450, cols], color="0.5", lw=0.8)
        ax.set(title=f"{name} ({len(cols)})", xlabel="Wavelength (nm)")
    axes[0].set_ylabel("Reflectance")
    save_figure(fig, out, "endmember_replicates")

    # repeatability: mean per-band variance between replicates
    swir = replicates.loc[2000:2450]
    variance = swir.T.groupby(sample_of(swir)).var().mean(axis=1).rename("mean_variance")
    report(variance, out, "replicate_variance", "Mean per-band variance between replicates (2000-2450 nm)")

    # averaged spectra used later vs plain replicate means
    averaged = pd.concat([data.load_powder_spectra("endmembers", minerals_as_columns=False),
                          data.load_powder_spectra("mixtures")], axis=1)
    plain = replicates.T.groupby(sample_of(replicates)).mean().T.loc[averaged.index, averaged.columns]
    diff = (averaged - plain).abs().max().rename("max_abs_difference")
    report(diff, out, "averaged_vs_replicate_mean", "Averaged spectra vs plain replicate mean")

    # reflectance -> SSA (H1, i = 45 deg, e = 0 deg)
    em = data.load_powder_spectra("endmembers")
    ssa = hapke.reflectance_to_ssa(em, incidence=45, emission=0)
    r = np.linspace(0, 1, 200)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(hapke.reflectance_to_ssa(r), r)
    axes[0].set(xlabel="Single-scattering albedo", ylabel="Reflectance", title="H1 model (i = 45°, e = 0°)",
                aspect="equal")
    for df, ax, label in [(em, axes[1], "Reflectance"), (ssa, axes[2], "SSA")]:
        for col, ls in zip(df.columns, ["-", "--", "-.", ":"]):
            ax.plot(df.index, df[col], ls, label=col.capitalize())
        ax.set(xlabel="Wavelength (nm)", ylabel=label, xlim=(df.index.min(), df.index.max()))
    axes[2].legend()
    save_figure(fig, out, "endmembers_reflectance_and_ssa")
    print(f"\nOutputs written to {out}")


if __name__ == "__main__":
    main()
