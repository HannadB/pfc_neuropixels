"""
===============================
Plot (:mod:`fklab.spikes.plot`)
===============================

.. currentmodule:: fklab.spikes.plot

Visualization of spike data.

"""
import warnings

import matplotlib.pyplot as plt
import numpy as np

try:
    import compressed_kde
except ImportError:
    try:
        import fklab.decode as compressed_kde
    except ImportError:
        raise ModuleNotFoundError(name="compressed_kde")

    warnings.warn(
        "the old deprecated package of the decoding lib is used. "
        "Consider removing this one and install instead the py-compressed-kde package."
    )

__all__ = ["plot_log_isi"]


def plot_log_isi(
    intervals, bandwidth=0.05, npoints=501, color="k", axes=None, compression=1.0
):
    """
    Plot log inter-spike interval distribution.

    Parameters
    ----------
    intervals : 1d-array like
        Inter-spike-intervals in seconds.
    bandwidth : float
        Gaussian bandwidth (in log scale) that determines
        the amount of smoothing.
    npoints : int
        Number of points to sample the distribution.
    color : valid matplotlib color
        Color of the plot.
    axes : Axes
        Destination axes.
    compression : float
        Level of compression for computing the distribution.

    Returns
    -------
    axes : Axes

    """

    range = np.log10([0.0001, 100])

    if axes is None:
        axes = plt.gca()

    # log-transform and remove NaNs and Infs
    intervals = np.asarray(intervals).ravel()
    intervals = np.log10(intervals)
    intervals = intervals[np.isfinite(intervals)]

    # compute probability density of intervals
    space = compressed_kde.EuclideanSpace(["isi"], bandwidth=bandwidth)

    isi_grid = np.linspace(*range, npoints)
    grid = space.grid([isi_grid])

    mix = compressed_kde.Mixture(space, threshold=compression)
    mix.merge(intervals)
    isi_density = mix.evaluate(grid)

    axes.fill_between(isi_grid, isi_density, color=color)

    axes.grid(True, axis="x")

    major_tick_locations = [-3, -2, -1, 0, 1]
    axes.set_xticks(
        np.log10(
            np.concatenate(
                [
                    np.linspace(10 ** x, 10 ** (x + 1), 10)
                    for x in major_tick_locations[:-1]
                ]
            )
        ),
        minor=True,
    )

    axes.set(xlabel="inter-spike interval", xticks=major_tick_locations)
    axes.set_xticklabels(["1 ms", "10 ms", "100 ms", "1 s", "10 s"], rotation=45)
    axes.set(yticks=[])

    return axes
