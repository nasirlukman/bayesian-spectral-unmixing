"""Unmixing the powder mixtures: FCLS vs Bayesian spectral unmixing.

The mixtures are unmixed in H1 SSA space with the four pure powders as
endmembers and compared with the weighed abundances.

Noise floor: a real mixture never matches the mixing model exactly, so the
half-Cauchy prior on the noise variance gets a lower bound, set as in the
thesis to (0.06 x data range)^2.

1. FCLS baseline.
2. BSU with a flat prior and with a sparse prior (alpha = 0.3).
3. BSU after each pre-processing step of script 04.

Run from the repository root:  python scripts/05_powder_unmixing.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import bsu
from _utils import output_dir, report, save_figure
from bsu import data, hapke, plotting, preprocessing

# pre-processing -> (function, Dirichlet proposal step, beta step, beta prior bounds)
VARIANTS = {
    "none": (lambda df: df, 1000, 1.0, (1e-7, 1e-3)),
    "continuum_removal": (preprocessing.continuum_removal, 300, 1.0, (1e-8, 1e-4)),
    "first_derivative": (preprocessing.first_derivative, 500, 1.0, (1e-11, 1e-6)),
    "normalisation": (preprocessing.unit_normalize, 500, 0.1, (1e-10, 1e-7)),
}


def noise_floor(E, Y, fraction=0.06):
    """(fraction x data range)^2, with the range taken over endmembers and mixtures."""
    values = np.concatenate([E.to_numpy().ravel(), Y.to_numpy().ravel()])
    return (fraction * (values.max() - values.min())) ** 2


def coverage(result, gt):
    lo, hi = result.interval(5, 95)
    return ((gt >= lo[gt.columns]) & (gt <= hi[gt.columns])).to_numpy().mean()


def main():
    out = output_dir(__file__)
    E = hapke.reflectance_to_ssa(data.load_powder_spectra("endmembers"))
    Y = hapke.reflectance_to_ssa(data.load_powder_spectra("mixtures"))
    gt = data.load_ground_truth()
    minerals = [m.capitalize() for m in gt.columns]
    floor = noise_floor(E, Y)

    # FCLS and BSU (flat and sparse prior)
    a_fcls = bsu.fcls(E, Y)
    common = dict(n_chains=4, n_iter=100_000, burn_in=10_000, thin=2, abundance_step=1000,
                  beta_step=1.0, variance_floor=floor, beta_bounds=(1e-7, 1e-3), seed=0)
    res_flat = bsu.unmix(E, Y, **common)
    res_sparse = bsu.unmix(E, Y, prior_alpha=[0.3] * 4, **common)

    per_sample = pd.DataFrame({"fcls": bsu.abundance_rmse(a_fcls, gt),
                               "bsu_flat": bsu.abundance_rmse(res_flat.abundances(), gt),
                               "bsu_sparse": bsu.abundance_rmse(res_sparse.abundances(), gt)}, index=gt.index)
    report(per_sample, out, "rmse_per_mixture", "Abundance RMSE per mixture (percentage points)")
    summary = pd.DataFrame({"mean_rmse": per_sample.mean(),
                            "ci90_coverage": [np.nan, coverage(res_flat, gt), coverage(res_sparse, gt)]})
    report(summary, out, "summary", f"Summary (variance floor {floor:.2e})")
    report(res_flat.summary(), out, "bsu_flat_posterior_summary", "BSU (flat prior) posterior summary")

    plotting.plot_predicted_vs_true(gt, {"BSU (median)": res_flat.abundances(), "FCLS": a_fcls}, names=minerals)
    save_figure(plt.gcf(), out, "predicted_vs_true")

    sample = "CKMQ1"
    draws = res_flat.abundance_samples(sample)
    fig, axes = plt.subplots(1, 4, figsize=(14, 3), sharey=True)
    for j, ax in enumerate(axes):
        ax.hist(draws[:, j], bins=40, density=True, color="0.6")
        ax.axvline(gt.loc[sample].iloc[j], color="tab:red", lw=2, label="Weighed")
        ax.axvline(np.median(draws[:, j]), color="tab:green", ls="-.", lw=2, label="BSU median")
        ax.axvline(a_fcls.loc[sample].iloc[j], color="k", ls="--", lw=1.5, label="FCLS")
        for q in (5, 95):
            ax.axvline(np.percentile(draws[:, j], q), color="tab:purple", ls=":", lw=1.5)
        ax.set_title(minerals[j])
    axes[-1].legend(fontsize=8)
    save_figure(fig, out, f"posterior_{sample}")
    save_figure(plotting.plot_corner(res_flat, spectrum=sample, truth=gt.loc[sample].to_numpy(),
                                     include_sigma2=False, labels=minerals), out, f"corner_{sample}")

    # with pre-processing
    rows = []
    for name, (process, a_step, b_step, bounds) in VARIANTS.items():
        Ep, Yp = process(E), process(Y)
        r = bsu.unmix(Ep, Yp, n_iter=100_000, burn_in=10_000, thin=2, abundance_step=a_step, beta_step=b_step,
                      variance_floor=noise_floor(Ep, Yp), beta_bounds=bounds, seed=1)
        rows.append({"preprocessing": name, "fcls_rmse": bsu.abundance_rmse(bsu.fcls(Ep, Yp), gt).mean(),
                     "bsu_rmse": bsu.abundance_rmse(r.abundances(), gt).mean(), "ci90_coverage": coverage(r, gt)})
    report(pd.DataFrame(rows).set_index("preprocessing"), out, "preprocessing", "Unmixing after pre-processing")
    print(f"\nOutputs written to {out}")


if __name__ == "__main__":
    main()
