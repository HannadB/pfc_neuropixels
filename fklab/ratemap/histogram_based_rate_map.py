"""
========================================================================
Histogram based rate map (:mod:`fklab.ratemap.histogram_based_rate_map`)
========================================================================

.. currentmodule:: fklab.ratemap.histogram_based_rate_map

Compute event rate map


"""
import numpy as np

import fklab.segments
from .utilities import _prepare_event_data
from fklab.signals.smooth import create_smoother

__all__ = ["ratemap", "general_tuning"]


def ratemap(
    *eventdata,
    stimdata=None,
    bins=51,
    binrange=None,
    smooth=None,
    stimduration=1.0,
    valid=None
):
    """Compute event rate map.

    .. note:: This function assumes that the stimulus at event times have already been computed by the caller.
        Use the convenience function general_tuning for a one-step method to generate rate maps from event times.

    Parameters
    ----------
    \*eventdata : (n,) or (n,d) arrays
        Arrays of d-dimensional stimulus at event times. Used to compute histogram of event count as a function of stimulus.
    stimdata : (m,) or (m,d) array
        Array of d-dimensional stimulus samples used to compute histogram of stimulus occupancy.
    bins : sequence or int, optional
        A sequence of arrays describing the monotonically increasing bin edges along each dimension. Or the number of bins
        for each dimension. Or the number of bins for all dimensions. See also np.histogramdd.
    binrange : sequence, optional
        Sequence of (lower, upper) tuples that specify the outer bin edges for each dimension.
        A None entry in the sequence means that the minimum and maximum of the stimdata are used.
        The default, None, is equivalent to passing a sequence of None values. See also np.histogramdd.
    smooth : float, sequence of floats, dict
        A float or sequence of floats specifies the bandwidth of the gaussian smoothing kernel for each dimension.
        A bandwidth of zero means no smoothing is applied for the corresponding dimension. By default,
        smoothing is performed unbiased (i.e. taking only into account valid bins) and with a gaussian kernel.
        The units of the bandwidth are the same as the input data (i.e. bandwidth values are relative to the bin
        sizes). More control over smoothing parameters can be obtained by using a dict with the following allowed keys:
        {kernel, bandwidth, delta and unbiased}.
    valid : nd array or Callable
        Set which bins are valid. The rates in invalid bins are set to NaN.
        If a nd array is given, its shape should match the shapeof the final
        rate map. If a callable is given, then it should accept nd arrays of
        bin centers for all dimensions and return an nd array with True/False
        for each bin.
    stimduration : scalar
        Duration of stimulus sample (in seconds).

    Returns
    -------
    event_rate : sequence of masked arrays
        Event rate computed for each bin in Hz.
    eventcount_density : sequence of masked arrays
        Spike count in each bin.
    occupancy_density : masked array
        Stimulus occupancy (in seconds) in each bin.
    binedges : sequence of arrays
        Bin edges used for computing histograms.

    """

    # CHECK ARGUMENTS

    stimdata = np.atleast_1d(stimdata)
    if stimdata.ndim == 1:
        stimdata = stimdata[:, None]

    if stimdata.ndim != 2 or stimdata.size == 0:
        raise ValueError("Expecting (n,) or (n,d) stimdata array where n>0 and d>0.")

    _, ndim = stimdata.shape

    eventdata = [np.atleast_1d(x) for x in eventdata]
    eventdata = [x[:, None] if x.ndim == 1 else x for x in eventdata]
    if any([x.ndim != 2 or x.shape[1] != ndim for x in eventdata]):
        raise ValueError("Expecting (n,{}) eventdata arrays.".format(ndim))

    smooth_options = {
        "kernel": "gaussian",
        "bandwidth": 0,
        "delta": None,
        "unbiased": True,
        "nansaszero": True,
        "axes": None,
    }

    if isinstance(smooth, (float, int, list, tuple, np.ndarray)):
        smooth_options["bandwidth"] = smooth
    elif isinstance(smooth, dict):
        smooth_options.update(smooth)
    elif not smooth is None:
        raise ValueError("Unrecognized smooth options.")

    # checking of valid argument is deferred until we know the bin edges

    # END CHECK ARGUMENTS

    # remove NaNs and Infs
    stimdata = stimdata[np.isfinite(stimdata).all(axis=1)]
    eventdata = [x[np.isfinite(x).all(axis=1)] for x in eventdata]

    # compute occupancy (in seconds)
    occupancy, binedges = np.histogramdd(stimdata, bins=bins, range=binrange)
    occupancy = occupancy * stimduration

    # compute event counts
    eventcount = [np.histogramdd(x, bins=binedges)[0] for x in eventdata]

    # check valid argument
    if callable(valid):
        bincenters = [0.5 * (b[:-1] + b[1:]) for b in binedges]
        points = np.meshgrid(*bincenters, indexing="ij")
        valid = valid(*points)
    elif not valid is None:
        valid = np.atleast_1d(valid).astype(dtype=np.bool)

    if not valid is None and valid.shape != occupancy.shape:
        raise ValueError(
            "Incorrect shape of validity array. "
            "Expecting {} array".format(occupancy.shape)
        )

    # set invalid bins to NaN
    if not valid is None:
        occupancy[~valid] = np.nan
        for x in eventcount:
            x[~valid] = np.nan

    # construct smoother
    if smooth_options["delta"] is None:
        smooth_options["delta"] = [np.nanmean(np.diff(b)) for b in binedges]

    smooth = create_smoother(ndim, **smooth_options)

    # apply smoothing
    occupancy = smooth(occupancy)
    eventcount = [smooth(x) for x in eventcount]

    # compute rate map
    with np.errstate(divide="ignore", invalid="ignore"):
        rate = [x / occupancy for x in eventcount]

    # mask result with mask
    if valid is not None:
        valid = ~valid
        rate = [np.ma.masked_array(x, valid) for x in rate]
        eventcount = [np.ma.masked_array(x, valid) for x in eventcount]
        occupancy = np.ma.masked_array(occupancy, valid)

    return rate, eventcount, occupancy, binedges


def general_tuning(
    *events, stimdata, t=None, dt=None, ndim=None, gap=None, segments=None, **kwargs
):
    """Compute rate maps.

    Parameters
    ----------
    *events : (n,) arrays
        One or more arrays with event times.
    stimdata : nd array
        Array of d-dimensional stimulus samples (one per row) used to compute
        histogram of stimulus occupancy.
    t : (m,) array, optional
        Array with timestamps for each position in stimdata.
    dt : float
        The duration of a single stimulus sample in stimdata. If not
        provided, it will be computed as np.nanmin(np.diff(t)). Note that if
        t and stimdata are not sampled at a regular time interval, than
        you must provide dt.
    ndim : int, optional
        Number of stimulus dimensions. By default set to stimdata.shape[-1].
    gap : float
        For determining the vectors at event times, gap will set the maximum
        time interval between the event time and the nearest available
        vector. By default, gap is set to 1.5 times dt such that no
        interpolation is performed across even the smallest gaps.
    segments : (n,2) array-like
        Time segments for selection of events and stimulus data.
    \*\*kwargs :
        Extra keyword arguments for ratemap function.

    Returns
    -------
    event_rate : sequence of masked arrays
        Event rate computed for each bin in Hz.
    eventcount_density : sequence of masked  arrays
        Spike count in each bin.
    occupancy_density : masked array
        Stimulus occupancy (in seconds) in each bin.
    binedges : sequence of arrays
        Bin edges used for computing histograms.

    """

    # CHECK ARGUMENTS

    # events
    events = [np.atleast_1d(x) for x in events]
    if any([x.ndim != 1 for x in events]):
        raise ValueError("Expecting 1d event arrays.")

    # stimdata
    stimdata = np.atleast_1d(stimdata)
    if stimdata.ndim == 1:
        stimdata = np.expand_dims(stimdata, -1)

    if ndim is None:
        ndim = stimdata.shape[-1]
    elif ndim == 1 and stimdata.shape[-1] != 1:
        stimdata = np.expand_dims(stimdata, -1)
    elif stimdata.shape[-1] != ndim:
        raise ValueError(
            "Expecting last stimulus array dimension to have size {}".format(ndim)
        )

    n = len(stimdata)

    # t and dt
    if t is None:
        dt = 1.0 if dt is None else float(dt)
        t = np.arange(n) * dt
    else:
        t = np.atleast_1d(t)
        if t.ndim != 1:
            raise ValueError("Expecting 1d time vector for stimulus samples.")
        dt = np.nanmin(np.diff(t)) if dt is None else float(dt)

    # gap
    gap = 1.5 * dt if gap is None else float(gap)

    # segments
    if not segments is None:
        segments = fklab.segments.check_segments(segments)

    # END CHECK ARGUMENTS

    event_stim, stimdata = _prepare_event_data(
        events, stimdata, t, 2, gap=gap, segments=segments
    )

    return ratemap(*event_stim, stimdata=stimdata, stimduration=dt, **kwargs)
