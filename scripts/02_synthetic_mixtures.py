"""Computer-generated mixtures: FCLS vs Bayesian spectral unmixing (BSU).

USGS splib07 spectra of calcite, quartz, muscovite and kaolinite (every 5th
band, 350-2500 nm) are mixed linearly with known abundances and Gaussian
noise, then unmixed with FCLS and BSU.

1. One mixture at increasing noise levels.
2. One hundred random mixtures (sigma = 0.05) in three settings: all four
   endmembers present; 2-4 endmembers present with a flat prior; and 2-4
   present with a sparse Dirichlet prior (alpha = 0.3). Reports abundance RMSE
   and how often the true abundance falls inside the 90 % credible interval.

Run from the repository root:  python scripts/02_synthetic_mixtures.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import bsu
from _utils import output_dir, report, save_figure
from bsu import data, plotting, synthetic

A_TRUE = np.array([0.1, 0.3, 0.4, 0.2])            # calcite, quartz, muscovite, kaolinite
# noise standard deviation -> (Dirichlet proposal step, beta step)
NOISE_LEVELS = {0.001: (1e6, 0.1), 0.005: (1e5, 1.0), 0.01: (1e4, 1.0), 0.05: (1e3, 0.1)}
BETA_BOUNDS = (1e-12, 1e-2)


def single_mixture(E_df, out, rng):
    E, wl = E_df.to_numpy(), E_df.index.to_numpy()
    rows, results, spectra = [], {}, {}
    for sd, (a_step, b_step) in NOISE_LEVELS.items():
        y = synthetic.linear_mixture(E, A_TRUE, sd, rng=rng)
        res = bsu.unmix(E_df, y, n_chains=4, n_iter=100_000, burn_in=10_000,
                        abundance_step=a_step, beta_step=b_step, beta_bounds=BETA_BOUNDS, seed=1)
        spectra[sd], results[sd] = y, res
        rows.append({"noise_sd": sd, "noise_var": sd**2,
                     "fcls_rmse": bsu.abundance_rmse(bsu.fcls(E, y)[0], A_TRUE)[0],
                     "bsu_rmse": bsu.abundance_rmse(res.abundances().to_numpy()[0], A_TRUE)[0],
                     "bsu_sigma2_median": res.median()["sigma2"].iloc[0],
                     "acceptance_abundance": res.acceptance[..., 0].mean(),
                     "acceptance_noise": res.acceptance[..., 1].mean()})
    report(pd.DataFrame(rows).set_index("noise_sd"), out, "single_mixture", "One mixture, increasing noise")

    sd = max(NOISE_LEVELS)
    fig, ax = plt.subplots(figsize=(9, 4))
    plotting.plot_posterior_spectra(results[sd], E, spectra[sd], wavelengths=wl, ax=ax)
    ax.plot(wl, E @ A_TRUE, color="tab:green", lw=1.5, label="Noise-free mixture")
    ax.set(xlabel="Wavelength (nm)", ylabel="Reflectance", title=f"Posterior spectra, noise sd = {sd}")
    ax.legend(fontsize=8)
    save_figure(fig, out, "posterior_spectra")

    fig = plotting.plot_corner(results[sd], truth=np.append(A_TRUE, sd**2),
                               labels=["Calcite", "Quartz", "Muscovite", "Kaolinite", "σ²"])
    save_figure(fig, out, "corner")


def random_mixtures(E, min_endmembers, seed, prior_alpha=1.0):
    Y, A = synthetic.random_mixtures(E, 100, noise_std=0.05, min_endmembers=min_endmembers, rng=seed)
    res = bsu.unmix(E, Y, n_chains=2, n_iter=100_000, burn_in=20_000, thin=5, abundance_step=1000,
                    beta_step=0.1, beta_bounds=BETA_BOUNDS, prior_alpha=[prior_alpha] * 4, seed=seed)
    lo, hi = res.interval(5, 95)
    inside = (A >= lo.iloc[:, :4].to_numpy()) & (A <= hi.iloc[:, :4].to_numpy())
    rmse = pd.DataFrame({"FCLS": bsu.abundance_rmse(bsu.fcls(E, Y), A),
                         "BSU": bsu.abundance_rmse(res.abundances().to_numpy(), A)})
    return rmse, inside, A


def main():
    out = output_dir(__file__)
    rng = np.random.default_rng(2024)
    E_df = data.load_usgs_endmembers(step=5)
    single_mixture(E_df, out, rng)

    E = E_df.to_numpy()
    experiments = {"full (4 endmembers)": random_mixtures(E, 4, 12),
                   "sparse (2-4 endmembers)": random_mixtures(E, 2, 11),
                   "sparse, prior alpha = 0.3": random_mixtures(E, 2, 11, prior_alpha=0.3)}
    summary = pd.DataFrame({name: {"fcls_mean_rmse": rmse["FCLS"].mean(), "bsu_mean_rmse": rmse["BSU"].mean(),
                                   "ci90_coverage_all": inside.mean(),
                                   "ci90_coverage_nonzero": inside[A > 0].mean()}
                            for name, (rmse, inside, A) in experiments.items()})
    report(summary, out, "random_mixtures", "100 random mixtures, noise sd = 0.05")

    fig, axes = plt.subplots(1, len(experiments), figsize=(15, 3.6), sharey=True)
    for ax, (name, (rmse, _, _)) in zip(axes, experiments.items()):
        bins = np.linspace(0, rmse.to_numpy().max(), 30)
        ax.hist(rmse["FCLS"], bins, alpha=0.75, label="FCLS", edgecolor="k")
        ax.hist(rmse["BSU"], bins, alpha=0.6, label="BSU", edgecolor="k")
        ax.set(title=name, xlabel="Abundance RMSE (percentage points)")
        ax.legend()
    axes[0].set_ylabel("Number of mixtures")
    save_figure(fig, out, "random_mixtures_rmse")
    print(f"\nOutputs written to {out}")


if __name__ == "__main__":
    main()
