"""
=============================================================
Utilities for replay analysis (:mod:`fklab.replay.utilities`)
=============================================================

.. currentmodule:: fklab.replay.utilities

Utilities for replay analysis.

"""

__all__ = ['compute_spatial_bias']

import numpy as np

def compute_spatial_bias(posterior, roi1, roi2):
    """Compute bias to spatial regions in posterior distributions.

    Parameters
    ----------
    posterior : 2d array
        Array with posterior probabilities which are the result
        of neural decoding of location. First dimension represents
        time and second dimension space.
    roi1, roi2 : slice or index array
        A slice object or array that can be used as an index into
        the posterior array's second dimension, and which defines s
        spatial region of interest.

    Returns
    -------
    bias : float
        The time-averaged difference (over time) between the summed
        posterior probabilities in the two regions of interest.
    magnitude : float
        The time-averaged absolute difference (over time) between the
        summed posterior probabilities in the two regions of interest.
    consistency : float
        The time-averaged sign of the difference between the summed
        posterior probabilities in the two regions of interest.
    (p1,p2) : 1d arrays
        The summed posterior probabilities in the two regions of
        interest for all time bins,

    """

    p1, p2 = [np.sum(posterior[:,roi], axis=1) for roi in [roi1, roi2]]
    delta = p2 - p1

    bias = np.mean(delta, axis=0)
    magnitude = np.mean(np.abs(delta), axis=0)
    consistency = np.mean(np.sign(delta), axis=0)

    return bias, magnitude, consistency, (p1, p2)
