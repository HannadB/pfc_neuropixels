"""
=====================================
Core tools (:mod:`fklab.spikes.core`)
=====================================

.. currentmodule:: fklab.spikes.core

Utilities for working with spike trains.

"""
import math

import numpy as np

import fklab.events
import fklab.io.neuralynx as nlx
import fklab.segments
import fklab.signals.core
import fklab.signals.smooth
import fklab.statistics.core
import fklab.utilities.general
from fklab.events import peri_event_histogram
from fklab.version._internal_version._version import __version__

__all__ = [
    "extract_spike_features",
    "nlx_extract_spike_features",
    "spike_histogram",
    "detect_bursts",
    "rate_contrast",
    "local_spike_train_shuffle",
]


def extract_spike_features(waveforms, inverted=True, dt=1.0):
    """Extract waveform peak, trough and peak-trough width.

    Parameters
    ----------
    waveforms : (spikes, samples, channels) array
    inverted : bool
        Indicate that waveforms are inverted. Peak, trough and width are computed
        for inverted signals. If inverted is False, inversion will be performed
        internally.
    dt : float
        Sampling period for calculating the peak-trough width.

    Returns
    -------
    peak, trough, width : arrays


    """
    peak = np.amax(waveforms, axis=1)
    trough = np.amin(waveforms, axis=1)
    width = np.argmin(waveforms, axis=1) - np.argmax(waveforms, axis=1)

    if not inverted:
        peak, trough, width = -trough, -peak, -width

    mx = np.argmax(peak, axis=1)

    width = dt * width[np.arange(width.shape[0]), mx]

    return peak, trough, width


# TODO: Transfer in another file (?)
def nlx_extract_spike_features(filename, time_window=None):
    """Extract spike waveform features from neuralynx spike file.

    Parameters
    ----------
    filename : str
    time_window : 2 element sequence

    Returns
    -------
    timestamps, peaks, widths : arrays

    """
    fid = nlx.NlxOpen(filename, correct_inversion=False)

    if time_window is None:
        timestamps = fid.data.time[:]
        waveforms = fid.data.waveform[:]
    else:
        data = fid.readdata(start=time_window[0], stop=time_window[1])
        timestamps = data.time
        waveforms = data.waveform

    peaks, _, widths = extract_spike_features(
        waveforms,
        inverted=fid.header["InputInverted"],
        dt=1000.0 / fid.header["SamplingFrequency"],
    )

    return timestamps, peaks, widths


def spike_histogram(events, bin_size=1.0, time_window=None, smooth=None, kind="rate"):
    """Bin spike events.

    Parameters
    ----------
    events : 1d array
    bin_size : float
    time_window : 2 element sequence
    smooth : float
    kind : 'count', 'rate', or 'binary'

    Returns
    -------
    time, histogram : arrays

    """
    events = np.sort(events)

    if time_window is None:
        time_window = [events[0], events[-1]]

    center_time = (time_window[0] + time_window[1]) / 2.0

    # we treat bin_size as fixed and expand time window if necessary
    num_bins = int(math.ceil((time_window[1] - time_window[0]) / bin_size))

    window_size = num_bins * bin_size

    bins = np.linspace(
        center_time - 0.5 * window_size, center_time + 0.5 * window_size, num_bins + 1
    )

    bins = np.vstack([bins[:-1], bins[1:]]).T

    y = fklab.events.event_bin(events, bins=bins, kind=kind)
    y = y.ravel()

    if not smooth is None:
        if kind in ["count", "bin"]:
            # convert to float
            y = y.astype(np.float)
        y = fklab.signals.smooth.kernelsmoothing.smooth1d(
            y, bandwidth=smooth, delta=bin_size
        )

    # bin center times
    t = np.mean(bins, axis=1)

    return t, y


def detect_bursts(
    time,
    mua,
    threshold=None,
    threshold_kind="raw",
    segments=None,
    minimum_duration=None,
    allowable_gap=None,
):
    """Detect bursts of activity in spike histogram

    Parameters
    ----------
    time : 1d array
    mua : 1d array
    threshold : float, sequence of floats, callable
    threshold_kind : 'raw', 'zscore', 'median', 'percentile'
    segments : (n,2) array-like
    minimum_duration : float
    allowable_gap: float

    Returns
    -------
    bursts : (n,2) segments
    (low, high) : threshold

    """
    threshold = fklab.signals.core.compute_threshold(
        time, mua, threshold, segments=segments, kind=threshold_kind
    )

    low, high = threshold[0], threshold[-1]

    bursts = fklab.signals.core.detect_mountains(
        mua,
        x=time,
        low=low,
        high=high,
        segments=segments,
        allowable_gap=allowable_gap,
        minimum_duration=minimum_duration,
    )

    return bursts, (low, high)


def rate_contrast(spike_t, segA, segB, measure="selectivity", nshuffle=250):
    """Compute rate contrast between two sets of time segments.

    Parameters
    ----------
    spike_t : 1d array or list of 1d arrays
        Spike times.
    segA, segB : (n,2) array or Segment
        Time segments for trials of two experimental conditions that
        will be contrasted.
    measure : {'selectivity', 'diff'} or callable
        The contrast measure.
    nshuffle : int
        The number of shuffles for statistical evaluation.

    Returns
    -------
    rate : (array, array)
        The rates in the segA and segB time windows
    m : array
        Rate contrast measure.
    m_shuffled : array
        Rate contrast measured of shuffled data.
    p : array
        P-values.

    """

    if not isinstance(spike_t, (tuple, list)):
        spike_t = [spike_t]

    segA, segB = [fklab.segments.check_segments(seg) for seg in (segA, segB)]

    if measure == "selectivity":
        measure = lambda a, b: (b - a) / (b + a)
    elif measure == "diff":
        measure = lambda a, b: b - a
    elif not callable(measure):
        raise ValueError("Expecting valid string or callable for measure argument.")

    rate = [fklab.events.event_rate(spike_t, segments=seg) for seg in (segA, segB)]

    m = measure(*rate)

    segAB = np.concatenate([segA, segB], axis=0)
    nA = len(segA)

    m_shuffled = np.zeros((nshuffle, len(spike_t)))

    for k in range(nshuffle):

        # randomly shuffle left/right segments
        segs = fklab.utilities.general.randomize(segAB, axis=0, group=1)[0]

        rate_shuffled = [
            fklab.events.event_rate(spike_t, segments=seg)
            for seg in (segs[:nA], segs[nA:])
        ]

        m_shuffled[k, :] = measure(*rate_shuffled)

    p = fklab.statistics.core.monte_carlo_pvalue(np.abs(m_shuffled), np.abs(m), axis=0)

    return rate, m, m_shuffled, p


def local_spike_train_shuffle(spike_t, bandwidth=1.0):
    """Perform local spike train shuffle

    Parameters
    ----------
    spike_t : 1d array
    bandwidth : float

    Returns
    -------
    spike_t : 1d array

    """
    shuffled_spikes = spike_t + np.random.normal(scale=bandwidth, size=spike_t.shape)
    shuffled_spikes = np.sort(shuffled_spikes)

    return shuffled_spikes
