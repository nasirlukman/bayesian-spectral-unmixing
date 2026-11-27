"""Bayesian spectral unmixing (BSU) with Hapke's model.

Code accompanying the MSc thesis *Bayesian approach on hyperspectral unmixing
of sandstone rock using Hapke's model* (M. N. Lukman, ITC – University of
Twente, 2024).
"""

from .fcls import fcls
from .hapke import invert_ssa, reflectance_to_ssa, ssa_to_reflectance
from .metrics import abundance_rmse, relative_reconstruction_error
from .sampler import BSUResult, sample_spectrum, unmix

__version__ = "1.0.0"

__all__ = [
    "BSUResult",
    "abundance_rmse",
    "fcls",
    "invert_ssa",
    "reflectance_to_ssa",
    "relative_reconstruction_error",
    "sample_spectrum",
    "ssa_to_reflectance",
    "unmix",
]
