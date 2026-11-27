"""Sandstone core: Bayesian unmixing of the mean image spectrum.

The worked example of the blog post
https://nasirlukman.github.io/blog/2024/bayes-unmixing/

Observed spectrum: mean, H1-SSA-transformed and normalised spectrum of a SWIR
hyperspectral image of a sandstone core. Endmembers: carbonate, quartz and
clay extracted from the same image with N-FINDR. Reference: QEMSCAN bulk
mineralogy. Produces trace/density, corner, ternary (needs ``mpltern``) and
posterior-spectra plots.

Run from the repository root:  python scripts/06_core_mean_spectrum.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

import bsu
from _utils import output_dir, report, save_figure
from bsu import data, plotting


def main():
    out = output_dir(__file__)
    y, E, qemscan = data.load_core_mean_spectrum()
    wl = y.index.to_numpy()
    names = [c.capitalize() for c in E.columns]

    res = bsu.unmix(E, y, n_chains=4, n_iter=100_000, burn_in=30_000, abundance_step=100,
                    beta_step=0.5, variance_floor=2.3e-5, beta_bounds=(1e-11, 1e-2), seed=1)
    est = res.mean().iloc[0][E.columns]
    lo, hi = res.interval(5, 95)
    table = pd.DataFrame({"qemscan": qemscan, "bsu_mean": est,
                          "p5": lo.iloc[0][E.columns], "p95": hi.iloc[0][E.columns]})
    report(table, out, "abundances", "Abundances")
    print(f"RMSE vs QEMSCAN: {np.sqrt(np.mean((est - qemscan) ** 2)):.4f}")
    print(f"Acceptance (abundance, noise): {res.acceptance.mean(axis=(0, 1)).round(2)}")

    # posterior density and trace per chain
    fig, axes = plt.subplots(3, 2, figsize=(12, 9), gridspec_kw={"width_ratios": [1, 2]})
    x = np.linspace(0, 1, 400)
    for j, name in enumerate(names):
        for c in range(res.samples.shape[1]):
            chain = res.samples[0, c, :, j]
            axes[j, 0].plot(x, gaussian_kde(chain)(x), lw=1)
            axes[j, 1].plot(chain, lw=0.4, alpha=0.7)
        axes[j, 0].axvline(est.iloc[j], color="tab:red", ls="--", label="Posterior mean")
        axes[j, 0].axvline(qemscan.iloc[j], color="tab:blue", ls=":", lw=2, label="QEMSCAN")
        axes[j, 0].set_title(f"Posterior of {name}")
        axes[j, 1].set_title(f"Trace of {name}")
    axes[0, 0].legend(fontsize=8)
    save_figure(fig, out, "trace")

    save_figure(plotting.plot_corner(res, truth=qemscan.to_numpy(), include_sigma2=False, labels=names),
                out, "corner")

    try:
        import mpltern  # noqa: F401

        draws = res.abundance_samples(0)[::20]
        density = gaussian_kde(draws[:, :2].T)(draws[:, :2].T)
        fig = plt.figure(figsize=(6.5, 5.5))
        ax = fig.add_subplot(projection="ternary")
        sc = ax.scatter(draws[:, 0], draws[:, 1], draws[:, 2], c=density, cmap="Oranges_r", s=2, alpha=0.6)
        ax.scatter(*qemscan.to_numpy(), marker="D", color="tab:blue", edgecolor="k", s=60, label="QEMSCAN")
        ax.scatter(*est.to_numpy(), marker="D", color="tab:red", edgecolor="k", s=60, label="Posterior mean")
        ax.set_tlabel(names[0])
        ax.set_llabel(names[1])
        ax.set_rlabel(names[2])
        ax.legend(loc="upper left", bbox_to_anchor=(-0.15, 1.05))
        fig.colorbar(sc, ax=ax, shrink=0.6, pad=0.12, label="Density")
        save_figure(fig, out, "ternary")
    except ImportError:
        print("mpltern not installed: skipping the ternary plot (pip install mpltern)")

    ax = plotting.plot_posterior_spectra(res, E, y, wavelengths=wl, percentiles=((1, 99), (5, 95), (25, 75)))
    ax.set(xlabel="Wavelength (nm)", ylabel="Normalised SSA")
    save_figure(ax.figure, out, "posterior_spectra")
    print(f"\nOutputs written to {out}")


if __name__ == "__main__":
    main()
