# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Gaussian-process and styled-primitive plotting helpers (matplotlib).

Adapted from the PyMC statistical-rethinking lecture utilities:
https://github.com/pymc-devs/pymc-examples/blob/main/examples/statistical_rethinking_lectures/utils.py
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from typing import Any

import matplotlib.axes as mpaxes
import matplotlib.pyplot as plt
import numpy as np
import scipy.stats as stats


def plot_scatter(
    xs: Sequence[float] | np.ndarray,
    ys: Sequence[float] | np.ndarray,
    **scatter_kwargs: Any,
) -> None:
    """Draw scatter plot with consistent style (e.g. unfilled points)."""
    defaults = {"alpha": 0.6, "lw": 3, "s": 80, "color": "C0", "facecolors": "none"}

    for k, v in defaults.items():
        val = scatter_kwargs.get(k, v)
        scatter_kwargs[k] = val

    plt.scatter(xs, ys, **scatter_kwargs)


def plot_line(
    xs: Sequence[float] | np.ndarray,
    ys: Sequence[float] | np.ndarray,
    **plot_kwargs: Any,
) -> None:
    """Plot line with consistent style (e.g. bordered lines)."""
    linewidth = plot_kwargs.get("linewidth", 3)
    plot_kwargs["linewidth"] = linewidth
    zorder = plot_kwargs.pop("zorder", 31)

    # Copy settings for background
    background_plot_kwargs = dict(plot_kwargs.items())
    background_plot_kwargs["linewidth"] = linewidth + 2
    background_plot_kwargs["color"] = "white"
    background_plot_kwargs.pop("label", None)  # no legend label for background

    plt.plot(xs, ys, **background_plot_kwargs, zorder=zorder - 1)
    plt.plot(xs, ys, **plot_kwargs, zorder=zorder)


def plot_errorbar(
    xs: Sequence[float] | np.ndarray,
    ys: Sequence[float] | np.ndarray,
    error_lower: Sequence[float] | np.ndarray,
    error_upper: Sequence[float] | np.ndarray,
    colors: str | Sequence[str] = "C0",
    error_width: float = 12,
    alpha: float = 0.3,
) -> None:
    """Draw thick y-error bars with consistent style."""
    if isinstance(colors, str):
        colors = [colors] * len(xs)
    elif len(colors) != len(xs):
        raise ValueError("colors must be a string or have the same length as xs.")
    for ii, (x, y, err_l, err_u) in enumerate(zip(xs, ys, error_lower, error_upper, strict=True)):
        marker, _, bar = plt.errorbar(
            x=x,
            y=y,
            yerr=np.array((err_l, err_u))[:, None],
            ls="none",
            color=colors[ii],
            zorder=1,
        )
        plt.setp(bar[0], capstyle="round")
        marker.set_fillstyle("none")
        bar[0].set_alpha(alpha)
        bar[0].set_linewidth(error_width)


def plot_x_errorbar(
    xs: Sequence[float] | np.ndarray,
    ys: Sequence[float] | np.ndarray,
    error_lower: Sequence[float] | np.ndarray,
    error_upper: Sequence[float] | np.ndarray,
    colors: str | Sequence[str] = "C0",
    error_width: float = 12,
    alpha: float = 0.3,
) -> None:
    """Draw thick x-error bars with consistent style."""
    if isinstance(colors, str):
        colors = [colors] * len(xs)
    elif len(colors) != len(xs):
        raise ValueError("colors must be a string or have the same length as xs.")
    for ii, (x, y, err_l, err_u) in enumerate(zip(xs, ys, error_lower, error_upper, strict=True)):
        marker, _, bar = plt.errorbar(
            x=x,
            y=y,
            xerr=np.array((err_l, err_u))[:, None],
            ls="none",
            color=colors[ii],
            zorder=1,
        )
        plt.setp(bar[0], capstyle="round")
        marker.set_fillstyle("none")
        bar[0].set_alpha(alpha)
        bar[0].set_linewidth(error_width)


def plot_kernel_function(
    kernel_function: Callable[[np.ndarray, np.ndarray], np.ndarray],
    max_distance: float = 1,
    resolution: int = 100,
    label: str | None = None,
    ax: mpaxes.Axes | None = None,
    **line_kwargs: Any,
) -> None:
    """Plot a (stationary) kernel function over a range of distances."""
    X = np.linspace(0, max_distance, resolution)[:, None]
    covariance = kernel_function(X, X)
    distances = np.linspace(0, max_distance, resolution)
    if ax is not None:
        plt.sca(ax)
    plot_line(distances, covariance[0, :], label=label, **line_kwargs)
    plt.xlim((0, max_distance))
    plt.ylim((-0.05, 1.05))
    plt.xlabel("|X1-X2|")
    plt.ylabel("covariance")
    if label is not None:
        plt.legend()


def plot_gaussian_process(
    X: np.ndarray,
    samples: Iterable[np.ndarray] | None = None,
    mean: np.ndarray | None = None,
    cov: np.ndarray | None = None,
    X_obs: np.ndarray | None = None,
    Y_obs: np.ndarray | None = None,
    uncertainty_prob: float = 0.89,
) -> None:
    """Plot GP samples and/or a mean function with an uncertainty band."""
    X = X.ravel()

    # Plot GP samples (``samples`` is optional — guard the default so the
    # function does not raise ``TypeError: 'NoneType' is not iterable`` when
    # called with only a mean/cov).
    for ii, sample in enumerate(() if samples is None else samples):
        label = "GP samples" if not ii else None
        plot_line(X, sample, color=f"C{ii}", linewidth=1, label=label)

    # Add GP mean, if provided
    if mean is not None:
        mean = mean.ravel()
        plot_line(X, mean, color="k", label="GP mean")

        # Add uncertainty around mean; requires covariance matrix
        if cov is not None:
            z = stats.norm.ppf(1 - (1 - uncertainty_prob) / 2)
            uncertainty = z * np.sqrt(np.diag(cov))
            plt.fill_between(
                X,
                mean + uncertainty,
                mean - uncertainty,
                alpha=0.1,
                color="gray",
                zorder=1,
                label="GP uncertainty",
            )

    # Add any training data points, if provided
    if X_obs is not None:
        if Y_obs is None:
            raise ValueError("Y_obs is required when X_obs is given")
        plot_scatter(X_obs, Y_obs, color="k", label="observations", zorder=100, alpha=1)

    plt.xlim((X.min(), X.max()))
    plt.ylim((-5, 5))
    plt.xlabel("x")
    plt.ylabel("y")
    plt.legend()


def gaussian_process_prior(
    X_pred: np.ndarray,
    kernel_function: Callable[[np.ndarray, np.ndarray], np.ndarray],
) -> Any:
    """Initialise a Gaussian-process prior distribution for the given kernel."""
    mean = np.zeros(X_pred.shape).ravel()
    cov = kernel_function(X_pred, X_pred)
    return stats.multivariate_normal(mean=mean, cov=cov, allow_singular=True)


def plot_gaussian_process_prior(
    kernel_function: Callable[[np.ndarray, np.ndarray], np.ndarray],
    n_samples: int = 3,
    figsize: tuple[float, float] = (10, 5),
    resolution: int = 100,
) -> np.ndarray:
    """Plot prior GP samples alongside the kernel function."""
    X = np.linspace(-5, 5, resolution)[:, None]

    prior = gaussian_process_prior(X, kernel_function)
    # scipy squeezes the sample axis when n_samples == 1.
    samples = np.asarray(prior.rvs(n_samples)).reshape(n_samples, resolution)

    _, axs = plt.subplots(1, 2, figsize=figsize)
    plt.sca(axs[0])
    plot_gaussian_process(X, samples=samples)

    plt.sca(axs[1])
    plot_kernel_function(kernel_function, color="k")
    plt.title("kernel function")
    return axs


def plot_2d_function(
    xrange: np.ndarray,
    yrange: np.ndarray,
    func: Callable[[np.ndarray, np.ndarray], np.ndarray],
    ax: mpaxes.Axes | None = None,
    **countour_kwargs: Any,
) -> Any:
    """Evaluate ``func(xs, ys)`` over a grid and plot the value contour.

    Parameters
    ----------
    xrange, yrange : np.ndarray
        The horizontal / vertical values to evaluate and plot.
    func : Callable
        Function of two arguments (xs, ys) returning a single value at each point.
    ax : matplotlib.axes.Axes, optional
        Axis to plot on; defaults to the current axis.

    Returns
    -------
    contour : matplotlib.contour.QuadContourSet
    """
    xs, ys = np.meshgrid(xrange, yrange)
    grid_shape = xs.shape
    xs = xs.ravel()
    ys = ys.ravel()

    value = func(xs, ys)

    if ax is not None:
        plt.sca(ax)

    return plt.contour(
        xs.reshape(grid_shape),
        ys.reshape(grid_shape),
        value.reshape(grid_shape),
        **countour_kwargs,
    )
