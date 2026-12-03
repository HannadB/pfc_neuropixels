"""
=======================================================
Spike train simulation (:mod:`fklab.spikes.simulation`)
=======================================================

.. currentmodule:: fklab.spikes.simulation

Functions for generating spike trains as inhomogeneous Poisson
processes for which the rate varies as a function of time,
as governed by the underlying tuning of the cell. Let's say that
a cell is tuned to behavioral variable *X*, with corresponding
tuning curve *R(x)*. For a time-varying X(t), the rate changes as
a function of time according to *R(X(t))*. With this rate function
we can now simulate an inhomogeneous Poisson spike train.

The module also has functions for modeling cells with spatial,
directional, speed or ego-centric boundary tuning.

"""
import numpy as np
import scipy.integrate
import scipy.interpolate
import scipy.stats

__all__ = [
    "inhomogeneous_poisson_rescale",
    "inhomogeneous_poisson_thinning",
    "gaussian_1d_place_field",
    "gaussian_2d_place_field",
    "directional_tuning",
    "linear_speed_tuning",
    "egocentric_boundary_tuning",
]


def inhomogeneous_poisson_rescale(rate, x=None):
    """Simulate inhomogeneous Poisson process.

    This function uses the rescaling method, in which the rate function
    is cumulatively integrated. Next, samples are drawn uniformly and
    inverted through the cumulative integral to obtain event times or
    locations.

    Parameters
    ----------
    rate : 1d array
        The rate function
    x : 1d array
        Corresponding x values (e.g. time) of the rate function.

    Returns
    -------
    events : 1d array
        Sorted event times/locations.

    """
    if x is None:
        x = np.arange(len(rate))

    # cumulatively integrate rate function
    cumulative_rate = scipy.integrate.cumtrapz(rate, x=x, initial=0)

    # determine number of events in interval
    n = np.random.poisson(cumulative_rate[-1])

    # uniformly sample cumulative rate function
    u = np.random.uniform(cumulative_rate[0], cumulative_rate[-1], n)

    # invert cumulative rate function to find event locations
    events = scipy.interpolate.interp1d(cumulative_rate, x, kind="linear")(u)
    events = np.sort(events)

    return events


def inhomogeneous_poisson_thinning(rate, x=None):
    """Simulate inhomogeneous Poisson process.

    This function uses the thinning method, in which a homogenous Poisson
    process is simulated with a mean rate that is equal to the maximum
    of the rate function. Next, individual events are accepted with
    a probability r/rmax, where r is the rate at the sampled event and
    rmax is the maximum of the rate function.

    Parameters
    ----------
    rate : 1d array
        The rate function
    x : 1d array
        Corresponding x values (e.g. time) of the rate function.

    Returns
    -------
    events : 1d array
        Sorted event times/locations.

    """
    if x is None:
        x = np.arange(len(rate))

    maxrate = np.max(rate)

    # determine number of events in interval given maximum rate
    n = np.random.poisson(maxrate * (x[-1] - x[0]))
    # get event locations
    u = np.sort(np.random.uniform(x[0], x[-1], n))

    # compute rate at each event
    urate = scipy.interpolate.interp1d(x, rate, kind="linear")(u)

    # perform thinning by assigning probability to each event
    p = np.random.uniform(0, 1, n)
    # and accept/reject based on rate relative to maximum rate
    u = u[p <= (urate / maxrate)]

    return u


def gaussian_1d_place_field(center=0, bandwidth=5.0, rate=10.0):
    """Gaussian 1D place field model.

    Parameters
    ----------
    center : float
    bandwidth : float
    rate : float
        Peak firing rate

    Returns
    -------
    model : function
        Calling model(x) returns the mean firing rate at location x.

    """
    pdf = scipy.stats.norm(center, bandwidth).pdf
    scale = rate / pdf(center)

    return lambda x: pdf(x) * scale


def gaussian_2d_place_field(center=None, bandwidth=5.0, rate=10.0):
    """Gaussian 1D place field model.

    Parameters
    ----------
    center : (2,) array-like
    bandwidth : float or (2,) array-like or (2,2) array-like
        If float or [float,float], specifies the standard deviation
        of the gaussian distribution in x and y dimensions.
        If (2,2) array-like, specifies the full covariance matrix.
    rate : float
        Peak firing rate

    Returns
    -------
    model : function
        Calling model(xy) returns the mean firing rate at location xy.
        Here, xy is a (n,2) array of x,y coordinates.

    """
    if center is None:
        center = np.zeros(2)
    else:
        center = np.asarray(center).ravel()
        if len(center) != 2:
            raise ValueError("Expecting 2-element center array.")

    if isinstance(bandwidth, (float, int)):
        bandwidth = bandwidth ** 2
    else:
        bandwidth = np.atleast_1d(bandwidth)
        if bandwidth.ndim == 1 and len(bandwidth) == 2:
            bandwidth = bandwidth ** 2
        elif bandwidth.shape != (2, 2):
            raise ValueError(
                "Expecting float, [float, float] bandwidth or (2,2) covariance matrix."
            )

    pdf = scipy.stats.multivariate_normal(center, bandwidth).pdf
    scale = rate / pdf(center)

    return lambda xy: pdf(xy) * scale


def directional_tuning(mu=0.0, kappa=5.0, rate=10.0):
    """1D directional tuning model.

    Parameters
    ----------
    mu : float
        Mean direction.
    kappa : float
        Concentration parameter of the Von Mises distribution.
    rate : float
        Peak firing rate

    Returns
    -------
    model : function
        Calling model(x) returns the mean firing rate at direction x.

    """
    pdf = scipy.stats.vonmises(kappa=kappa, loc=mu).pdf
    scale = rate / pdf(mu)

    return lambda h: pdf(h) * scale


def linear_speed_tuning(baserate=0.0, slope=1.0):
    """Linear speed tuning model.

    Parameters
    ----------
    baserate : float
    slope : float
        Change in firing rate for 1 unit of change in speed.

    Returns
    -------
    model : function
        Calling model(x) returns the mean firing rate at speed x.

    """
    return lambda speed: np.clip(baserate + slope * speed, 0, None)


def egocentric_boundary_tuning(
    distance, distance_scale=1.0, mu=0.0, kappa=5.0, rate=10.0
):
    """Egocentric boundary tuning model.

    Parameters
    ----------
    distance : float
    distance_scale : float
    mu : float
        Mean direction.
    kappa : float
        Concentration parameter of the Von Mises distribution.
    rate : float
        Peak firing rate

    Returns
    -------
    model : function
        Calling model(distance, phi) returns the mean firing rate at speed
        distance and angle phi.

    """
    k = distance / distance_scale

    gamma = scipy.stats.gamma(a=k, scale=distance_scale).pdf
    vonmises = scipy.stats.vonmises(loc=mu, kappa=kappa).pdf
    scale = rate / (gamma((k - 1) * distance_scale) * vonmises(mu))

    return lambda dist, phi: scale * gamma(dist) * vonmises(phi)
