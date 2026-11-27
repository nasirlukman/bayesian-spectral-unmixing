"""Which mixing model? Linear reflectance vs Hapke SSA (H1, H2, H3).

Applies the weighed abundances of each powder mixture to the endmember spectra
and measures how well the result reproduces the measured mixture, in four
representations:

    LMM  reflectance, linear mixing
    H1   SSA, isotropic scattering, closed-form inversion
    H2   SSA, two-term Legendre phase function (b = -0.4, c = 0.25)
    H3   SSA, double Henyey-Greenstein phase function (b = 0.23, c = -0.1)

Score: relative reconstruction error, RMSE / data range x 100, per mixture and
averaged (ARE).

Run from the repository root:  python scripts/03_mixing_models.py
"""

import matplotlib.pyplot as plt
import pandas as pd

from _utils import output_dir, report, save_figure
from bsu import data, hapke
from bsu.metrics import relative_reconstruction_error

MODELS = {
    "LMM": lambda r: r,
    "H1": lambda r: hapke.reflectance_to_ssa(r),
    "H2": lambda r: hapke.invert_ssa(r, phase="legendre", b=-0.4, c=0.25),
    "H3": lambda r: hapke.invert_ssa(r, phase="double_hg", b=0.23, c=-0.1),
}


def main():
    out = output_dir(__file__)
    em = data.load_powder_spectra("endmembers")
    mix = data.load_powder_spectra("mixtures")
    gt = data.load_ground_truth()

    observed, modeled = {}, {}
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6), sharex=True)
    for ax, (name, transform) in zip(axes, MODELS.items()):
        E, Y = transform(em), transform(mix)
        observed[name] = Y
        modeled[name] = pd.DataFrame(E.to_numpy() @ gt.T.to_numpy(), index=Y.index, columns=Y.columns)
        for col, ls in zip(E.columns, ["-", "--", "-.", ":"]):
            ax.plot(E.index, E[col], ls, label=col.capitalize())
        ax.set(title=name, xlabel="Wavelength (nm)", ylabel="Reflectance" if name == "LMM" else "SSA")
    axes[-1].legend(fontsize=8)
    save_figure(fig, out, "endmembers_per_model")

    re = pd.DataFrame({name: relative_reconstruction_error(observed[name], modeled[name]) for name in MODELS},
                      index=mix.columns)
    report(re, out, "reconstruction_error", "Reconstruction error per mixture (%)")
    report(re.mean().rename("ARE"), out, "average_reconstruction_error", "Average reconstruction error (%)")

    fig, axes = plt.subplots(2, 4, figsize=(14, 6), sharex=True, sharey="row")
    for row, name in enumerate(["LMM", "H1"]):
        for ax, s in zip(axes[row], ["CM1", "CM2", "CM3", "CM4"]):
            ax.plot(observed[name].index, observed[name][s], label="Measured")
            ax.plot(modeled[name].index, modeled[name][s], "--", label="Reconstructed")
            ax.set_title(f"{name} {s}")
        axes[row, 0].set_ylabel("Reflectance" if name == "LMM" else "SSA")
    axes[0, -1].legend()
    save_figure(fig, out, "measured_vs_reconstructed")
    print(f"\nOutputs written to {out}")


if __name__ == "__main__":
    main()
