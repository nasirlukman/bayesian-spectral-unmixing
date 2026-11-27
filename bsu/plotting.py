"""Plotting helpers for BSU results."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from .sampler import BSUResult

__all__ = ["plot_trace", "plot_corner", "plot_posterior_spectra", "plot_predicted_vs_true"]


def plot_trace(result: BSUResult, spectrum=0, parameters=None, axes=None):
    """Trace plot of every chain for the chosen parameters (default: abundances and sigma2)."""
    idx = result.spectrum_names.index(spectrum) if isinstance(spectrum, str) else spectrum
    names = result.parameter_names
    params = parameters or names[:-1]
    if axes is None:
        _, axes = plt.subplots(len(params), 1, figsize=(9, 1.8 * len(params)), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, p in zip(axes, params):
        j = names.index(p)
        for c in range(result.samples.shape[1]):
            ax.plot(result.samples[idx, c, :, j], lw=0.5, alpha=0.8)
        ax.set_ylabel(p)
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("Kept sample")
    return axes


def plot_corner(result: BSUResult, spectrum=0, truth=None, include_sigma2: bool = True, **kwargs):
    """Corner plot (requires the ``corner`` package) with optional true values overplotted."""
    import corner

    idx = result.spectrum_names.index(spectrum) if isinstance(spectrum, str) else spectrum
    k = result.n_endmembers + (1 if include_sigma2 else 0)
    data = result.pooled(idx)[:, :k]
    kwargs.setdefault("labels", result.parameter_names[:k])
    kwargs.setdefault("quantiles", [0.05, 0.5, 0.95])
    kwargs.setdefault("show_titles", True)
    kwargs.setdefault("title_fmt", ".3g")
    fig = corner.corner(data, **kwargs)
    median = np.median(data, axis=0)
    corner.overplot_lines(fig, median, color="tab:red")
    if truth is not None:
        t = np.full(k, np.nan)
        t[: len(truth)] = truth
        corner.overplot_lines(fig, t, color="tab:green")
        corner.overplot_points(fig, t[None], marker="s", color="tab:green")
    return fig


def plot_posterior_spectra(result: BSUResult, E, y, spectrum=0, wavelengths=None, ax=None,
                           percentiles=((5, 95), (25, 75))):
    """Observed spectrum against the distribution of modelled spectra ``E @ a``."""
    spectra = result.posterior_spectra(E, spectrum)
    x = np.arange(spectra.shape[0]) if wavelengths is None else np.asarray(wavelengths)
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4))
    alphas = np.linspace(0.25, 0.6, len(percentiles))
    for (lo, hi), a in zip(percentiles, alphas):
        ax.fill_between(x, np.percentile(spectra, lo, axis=1), np.percentile(spectra, hi, axis=1),
                        color="tab:red", alpha=a, lw=0, label=f"P{lo}–P{hi}")
    ax.plot(x, np.median(spectra, axis=1), color="maroon", lw=1.5, label="Posterior median")
    ax.plot(x, np.asarray(y).ravel(), "k--", lw=1.2, label="Observed")
    ax.set_xlim(x.min(), x.max())
    ax.legend(loc="best")
    ax.grid(alpha=0.3)
    return ax


def plot_predicted_vs_true(true, estimates: dict, names=None, axes=None):
    """One panel per endmember: estimated vs true abundance for several methods.

    ``estimates`` maps a method name to an ``(n_spectra, n_endmembers)`` array or DataFrame.
    """
    true = np.asarray(true)
    k = true.shape[1]
    names = names or [f"em{j}" for j in range(k)]
    if axes is None:
        _, axes = plt.subplots(1, k, figsize=(3.2 * k, 3.4), sharex=True, sharey=True)
    markers = ["D", "+", "o", "x", "^"]
    for j, ax in enumerate(np.atleast_1d(axes)):
        ax.plot([0, 1], [0, 1], "k--", alpha=0.4, lw=1)
        for m, (label, est) in enumerate(estimates.items()):
            ax.scatter(np.asarray(est)[:, j], true[:, j], s=22, marker=markers[m % len(markers)], label=label)
        ax.set_title(names[j])
        ax.set_xlabel("Estimated abundance")
        ax.set_aspect("equal")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].set_ylabel("True abundance")
    np.atleast_1d(axes)[-1].legend(loc="lower right")
    return axes
