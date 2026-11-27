"""Effect of spectral pre-processing on the mixing model.

As in script 03, reconstructs the powder mixtures from their weighed
abundances, now after each pre-processing step, in reflectance and in H1 SSA:
none, convex-hull continuum removal, first derivative, unit-vector
normalisation.

Run from the repository root:  python scripts/04_spectral_processing.py
"""

import matplotlib.pyplot as plt
import pandas as pd

from _utils import output_dir, report, save_figure
from bsu import data, hapke, preprocessing
from bsu.metrics import relative_reconstruction_error

SPACES = {"reflectance": lambda r: r, "ssa_h1": hapke.reflectance_to_ssa}
STEPS = {
    "none": lambda df: df,
    "continuum_removal": preprocessing.continuum_removal,
    "first_derivative": preprocessing.first_derivative,
    "normalisation": preprocessing.unit_normalize,
}


def main():
    out = output_dir(__file__)
    em = data.load_powder_spectra("endmembers")
    mix = data.load_powder_spectra("mixtures")
    gt = data.load_ground_truth()

    table = {}
    for space, to_space in SPACES.items():
        for step, process in STEPS.items():
            E, Y = process(to_space(em)), process(to_space(mix))
            modeled = E.to_numpy() @ gt.T.to_numpy()
            table[(space, step)] = relative_reconstruction_error(Y.to_numpy(), modeled).mean()
    are = pd.Series(table).unstack(0)[list(SPACES)].loc[list(STEPS)]
    report(are, out, "average_reconstruction_error", "Average reconstruction error (%) by pre-processing")

    ssa = hapke.reflectance_to_ssa(em)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for ax, (step, process) in zip(axes.flat, STEPS.items()):
        processed = process(ssa)
        for col, ls in zip(processed.columns, ["-", "--", "-.", ":"]):
            ax.plot(processed.index, processed[col], ls, label=col.capitalize())
        ax.set_title(step.replace("_", " "))
    axes[0, 0].legend(fontsize=8)
    save_figure(fig, out, "ssa_endmembers_preprocessed")
    print(f"\nOutputs written to {out}")


if __name__ == "__main__":
    main()
