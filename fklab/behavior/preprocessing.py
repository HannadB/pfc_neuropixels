"""

.. currentmodule:: fklab.behavior.preprocessing

Utilities to pre-process and correct position tracking data


"""
from fklab.version._internal_version._version import __version__

__all__ = [
    "check_inclusion",
    "remove_jumps",
    "interpolate_gaps",
    "check_diode_distance",
    "interpolate_hd",
    "compute_head_direction",
    "compute_velocity",
    "compute_position",
    "correct_diode_coordinates",
]

import warnings

import numpy as np
import scipy.interpolate

from fklab.segments import Segment
import fklab.signals.smooth
import fklab.statistics.circular
from functools import reduce


def check_inclusion(xy, include_regions=[], exclude_regions=[], invalid_prior=None):
    """Check if coordinates fall inside inclusive regions and outside exclusive regions.

    Parameters
    ----------
    xy : (n,2) array
        x,y coordinates
    include_regions : sequence of shapes, optional
    exclude_regions : sequence of shapes, optional
    invalid_prior : (n,) bool array, optional
        indicates which coordinates, if any, have already been invalidated

    Returns
    -------
    valid : (n,) bool array
        indicates which coordinates are inside at least one of the
        inclusive regions and outside all of the exclusive regions.
    """
    if invalid_prior is None:
        invalid_prior = np.zeros(len(xy), dtype=np.bool)

    if not isinstance(include_regions, (tuple, list)):
        include_regions = [include_regions]

    if not isinstance(exclude_regions, (tuple, list)):
        exclude_regions = [exclude_regions]

    if len(include_regions) == 0:
        included = True
    else:
        included = reduce(
            np.logical_or, (roi.contains(xy) for roi in include_regions), False
        )

    excluded = reduce(
        np.logical_or, (roi.contains(xy) for roi in exclude_regions), invalid_prior
    )

    valid = np.logical_and(np.logical_not(excluded), included)

    return valid


from numba import jit


@jit(nopython=True)
def remove_jumps(t, xy, jumpsize, jumpduration=0.1):
    """Remove short-lasting jumps in position record.

    Parameters
    ----------
    t : (n,) array
        time vector
    xy : (n,2) array
        x,y coordinates
    jumpsize : scalar
        the maximum shift in position that is not yet considered a jump. Should be expressed in the same coordinates as xy
    jumpduration : float
        the maximum duration (in the same units as t) of a jump. If a jump lasts longer than maxduration, it will not be
        removed (as it may not actually be a jump)

    Returns
    -------
    xy : (n,2) array
        corrected x,y coordinated (positions during jumps are set to np.nan)
    jumps : sequence
        a list of [start,end] indices for each detected jump

    """
    xy = xy.copy()

    # only work with the valid coordinates
    valid = np.flatnonzero(np.logical_not(np.isnan(xy[:, 0])))

    if len(valid) < 2:
        return xy, [[np.int64(x) for x in range(0)]]

    last_valid = valid[0]
    found_jump = False
    jumps = [[np.int64(x) for x in range(0)]]

    # loop through all valid coordinates
    for idx in valid[1:]:

        # compute time since and distance to last valid coordinate
        dx = t[idx] - t[last_valid]
        dy = np.sqrt(np.sum((xy[idx] - xy[last_valid]) ** 2))

        if not found_jump and dy / (idx - last_valid) > jumpsize:
            # we detected a jump larger than the threshold
            found_jump = True

        if found_jump and (dy <= jumpsize or dx >= jumpduration):
            # and now we detected a jump back within the maximum allowed duration
            # or this a long jump
            if dx < jumpduration:
                xy[last_valid:idx, :] = np.NaN
                jumps.append([last_valid, idx])

            found_jump = False

        if not found_jump:
            last_valid = idx

    return xy, jumps


def interpolate_gaps(t, xy, interp_gap):
    """Interpolate over gaps in position record.

    Parameters
    ----------
    t : (n,) array
        time vector
    xy : (n,2) array
        x,y coordinates
    interp_gap : float
        maximum duration of a gap that should be interpolated over

    Returns
    -------
    xy : (n,2) array
        corrected x,y coordinates

    """
    xy = xy.copy()

    # small gap interpolation
    invalid = np.isnan(xy[:, 0])
    valid = np.logical_not(invalid)
    # create index segments for all invalid gaps
    invalid_segments = Segment.fromlogical(invalid)
    # select small gaps
    invalid_segments = invalid_segments[
        (t[invalid_segments.stop] - t[invalid_segments.start]) < interp_gap
    ]
    if len(invalid_segments) > 0:
        # construct index vector for all small gaps
        invalid_indices = np.concatenate(
            [np.arange(start, stop + 1) for start, stop in invalid_segments]
        )
        # interpolate small gaps
        fcn = scipy.interpolate.interp1d(
            t[valid],
            xy[valid, :],
            kind="linear",
            bounds_error=False,
            axis=0,
            assume_sorted=True,
        )
        xy[invalid_indices, :] = fcn(t[invalid_indices])

    return xy


def check_diode_distance(diode1, diode2, threshold=1.5):
    """Remove instances where diode distance is too small/large.

    Parameters
    ----------
    diode1 : (n,2) array
        x,y coordinates of first diode
    diode2 : (n,2) array
        x,y coordinates of second diode
    threshold : float
        multiplier for inter-quartile range that determines lower and
        upper bounds for the diode distance.

    Returns
    -------
    diode1, diode2 : (n,2) array
        corrected diode x,y coordinates
    """
    diode1 = diode1.copy()
    diode2 = diode2.copy()

    distance = np.sqrt(np.sum((diode1 - diode2) ** 2, axis=1))

    # compute median, quartiles and inter-quartile range (iqr)

    stats = np.nanpercentile(distance, [25, 50, 75])
    if (np.isnan(stats)).all():
        return diode1, diode1, (np.nan, (np.nan, np.nan))

    iqr = stats[2] - stats[0]

    # set bounds to median +/- threshold * inter-quartile range
    lowbound = stats[1] - threshold * iqr
    highbound = stats[1] + threshold * iqr

    # invalidate diode coordinates when diode distance is out of range
    invalid = np.logical_or(distance < lowbound, distance > highbound)

    diode1[invalid, :] = np.NaN
    diode2[invalid, :] = np.NaN

    return diode1, diode2, (stats[1], (lowbound, highbound))


def interpolate_hd(t, diode1, diode2, interp_gap=0.5):
    """Interpolate diode distance and head direction when coordinates of one of the diodes are missing.

    Parameters
    ----------
    t : (n,) array
        time vector
    diode1 : (n,2) array
        x,y coordinates of first diode
    diode2 : (n,2) array
        x,y coordinates of second diode
    interp_gap : float, optional
        maximum gap size that can be interpolated

    Returns
    -------
    diode1, diode2 : (n,2) array
        corrected diode x,y coordinates
    """
    diode1 = diode1.copy()
    diode2 = diode2.copy()

    # compute head direction and diode distance
    hd = np.arctan2(diode2[:, 1] - diode1[:, 1], diode2[:, 0] - diode1[:, 0])
    distance = np.sqrt(np.sum((diode1 - diode2) ** 2, axis=1))

    idx = np.flatnonzero(np.logical_not(np.isnan(hd)))

    if len(idx) < 2:
        return diode1, diode2

    # interpolate head direction
    hd[idx] = np.unwrap(hd[idx])
    hd = scipy.interpolate.interp1d(
        idx, hd[idx], kind="linear", bounds_error=False, assume_sorted=True
    )(np.arange(len(hd)))

    # interpolate diode distance
    distance = scipy.interpolate.interp1d(
        idx, distance[idx], kind="linear", bounds_error=False, assume_sorted=True
    )(np.arange(len(distance)))

    # find all elements where diode1 is invalid, but not diode2 and vice versa
    # and compute interpolated position of missing diode
    diode1_invalid = np.isnan(diode1[:, 0])
    diode2_invalid = np.isnan(diode2[:, 0])

    selection = np.logical_and(diode1_invalid, np.logical_not(diode2_invalid))

    # only select small gaps
    selection = Segment.fromlogical(selection)

    if (
        len(selection) > 0
        and len(selection[(t[selection.stop] - t[selection.start]) < interp_gap]) > 0
    ):
        selection = selection[(t[selection.stop] - t[selection.start]) < interp_gap]
        selection = np.concatenate(
            [np.arange(start, stop + 1) for start, stop in selection]
        )

        diode1[selection, 0] = (
            diode2[selection, 0] - np.cos(hd[selection]) * distance[selection]
        )
        diode1[selection, 1] = (
            diode2[selection, 1] - np.sin(hd[selection]) * distance[selection]
        )

    selection = np.logical_and(diode2_invalid, np.logical_not(diode1_invalid))

    # only select small gaps
    selection = Segment.fromlogical(selection)

    if (
        len(selection) > 0
        and len(selection[(t[selection.stop] - t[selection.start]) < interp_gap]) > 0
    ):
        selection = selection[(t[selection.stop] - t[selection.start]) < interp_gap]
        selection = np.concatenate(
            [np.arange(start, stop + 1) for start, stop in selection]
        )

        diode2[selection, 0] = (
            diode1[selection, 0] + np.cos(hd[selection]) * distance[selection]
        )
        diode2[selection, 1] = (
            diode1[selection, 1] + np.sin(hd[selection]) * distance[selection]
        )

    return diode1, diode2


def compute_head_direction(diode1, diode2, orientation=0, dx=1.0, smooth=None):
    """Compute head direction.

    Parameters
    ----------
    diode1 : (n,2) array
        x,y coordinates of first diode
    diode2 : (n,2) array
        x,y coordinates of second diode
    orientation : float, optional
        head direction is normally aligned with the two diodes with
        diode 1 pointing to 0 radians. If the diodes are rotated
        relatively to the animal's head, then this can be corrected by
        specifying the orientaion. For example, if the diodes are mounted
        with a clock-wise rotation such that diode 1 is pointing to the
        right and diode 2 is pointing to the left, then the orientation
        is -0.5*pi.
    dx : float, optional
        time period between samples (for smoothing)
    smooth : float, optional
        smoothing bandwidth

    Returns
    -------
    hd : (n,) array
        head direction in radians
    """
    # smooth position before computing head direction
    if not smooth is None:
        diode1 = fklab.signals.smooth.smooth1d(
            diode1, axis=0, delta=dx, bandwidth=smooth, unbiased=True, nansaszero=True
        )
        diode2 = fklab.signals.smooth.smooth1d(
            diode2, axis=0, delta=dx, bandwidth=smooth, unbiased=True, nansaszero=True
        )

    hd = np.arctan2(diode1[:, 1] - diode2[:, 1], diode1[:, 0] - diode2[:, 0])
    hd = hd + orientation
    hd = fklab.statistics.circular.wrap(hd)

    return hd


def compute_velocity(xy, dx=1.0, smooth=None):
    """Compute velocity.

    Parameters
    ----------
    xy : (n,2) array
        x,y coordinates
    dx : float, optional
        time period between samples (for smoothing)
    smooth : float, optional
        smoothing bandwidth

    Returns
    -------
    vel : (n,) complex array
        velocity as a complex number. To compute speed, use np.abs(vel).
        To compute movement direction, use np.angle(vel).

    """

    vel = np.gradient(xy[:, 0], dx) + np.gradient(xy[:, 1], dx) * 1.0j

    if not smooth is None:
        vel = fklab.signals.smooth.smooth1d(
            vel, delta=dx, bandwidth=smooth, unbiased=True, nansaszero=True
        )

    return vel


def compute_position(diodes, robust=True):
    """Compute position from diode coordinates.

    Parameters
    ----------
    diodes : (n,2) array or sequences of such arrays
        x,y coordinates of one or more diodes
    robust : bool, optional
        perform a nanmean across diodes, such that if a certain diode
        position is missing, the position will be computed from the
        remaining diodes. Otherwise, NaN values in one diode are propagated
        to the the final x,y position.
    """
    if not isinstance(diodes, (list, tuple)):
        diodes = [diodes]

    if len(diodes) < 1:
        raise ValueError("Please provide diode coordinates")
    elif len(diodes) == 1:
        return diodes[0].copy()

    xy = np.dstack(diodes)

    if robust and len(xy) > 0:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "Mean of empty slice")
            xy = np.nanmean(xy, axis=2)
    else:
        xy = np.mean(xy, axis=2)

    return xy


def correct_diode_coordinates(
    t,
    diodes,
    regions=False,
    jumps=False,
    small_gaps=dict(enabled=True, gap_size=0.2),
    diode_distance=dict(enabled=True, threshold=1.5),
    missing_diode=False,
    large_gaps=dict(enabled=True, gap_size=0.5),
    time_windows=dict(enabled=False, windows=None),
):
    """Apply multiple corrections to tracked diode coordinates.

    Diode coordinates are passed through a sequence of corrective steps,
    each of which can be enabled/disabled and configured:

    1. Invalidate all coordinates that are inside exclude regions or
       that are not inside include regions. See check_inclusion.
    2. Invalidate all samples that are within specified time windows.
    3. Remove sudden jumps over ceratin size and maximum duration. See remove_jumps.
    4. Interpolate small gaps. See interpolate_gaps
    5. Invalidate coordinates where distance between two diodes is too
       small or too large. See check_diode_distance.
    6. Interpolate coordinates if the coordinates of one out of two
       diodes are missing. See interpolate_hd
    7. Interpolate large gaps. See interpolate_gaps

    See Also
    --------
    check_inclusion
    remove jumps
    interpolate_gaps
    check_diode_distance
    interpolate_hd

    Parameters
    ----------
    diodes : (N,2) array or [ (N,2) array, (N,2) array ]
    regions : dict
        Options for testing if coordinates are within permissible regions.
        Valid keys are: enabled, include_regions and exclude_regions. If regions is not a dict, the inclusion test is skipped.
    time_windows : dict
        Options for invalidating samples in time window. Valid keys are: enabled
        and windows.
    jumps : dict
        Options for removing sudden jumps. Valid keys are: enabled, size, and duration. If jumps is not a dict,
        the jump test is skipped.
    small_gaps : dict
        Options for gap interpolation. Valid keys are: enabled, gap_size. If small_gaps is not a dict,
        this interpolation step is skipped.
    diode_distance : dict
        Options for removing invalidating coordinates based on the distance
        between two diodes. Valid keys are: enabled, threshold. If diode_distance is not a dict or only a single diode
        is provided, then this test will be skipped.
    missing_diode : dict
        Options for interpolating coordinates if one out of two diodes is missing. Valid keys are: enabled, gap_size.
        If missing_diode is not a dict, or only a single diode os provided, then this interpolation step is skipped.
    large_gaps : dict
        Options for gap interpolation. Valid keys are: enabled, gap_size. If large_gaps is not a dict, this interpolation step is skipped.

    Returns
    -------
    diodes
    """
    converted = False
    if not isinstance(diodes, (tuple, list)):
        converted = True
        diodes = [diodes]

    # make copy
    diodes = [d.copy() for d in diodes]
    if (
        isinstance(regions, dict)
        and regions.get("enabled", True)
        and (
            regions.get("include_regions", []) != []
            or regions.get("exclude_regions", []) != []
        )
    ):

        for d in diodes:
            valid = check_inclusion(
                d,
                include_regions=regions.get("include_regions", []),
                exclude_regions=regions.get("exclude_regions", []),
            )
            d[np.logical_not(valid), :] = np.NaN

    # to do: remove time windows
    windows = None
    if not isinstance(time_windows, dict):
        windows = time_windows
    elif time_windows.get("enabled", False):
        windows = time_windows.get("windows", None)

    if not windows is None:
        windows = Segment(windows)
        invalid = windows.contains(t)[0]
        for d in diodes:
            d[invalid, :] = np.NaN

    if isinstance(jumps, bool):
        jumps = dict(enabled=jumps)
    elif not isinstance(jumps, dict):
        raise ValueError("Expected dictionary for jumps options")

    jumps = dict(
        [["enabled", False], ["size", 20], ["duration", 1.0]] + list(jumps.items())
    )

    if isinstance(small_gaps, bool):
        small_gaps = dict(enabled=small_gaps)
    elif not isinstance(small_gaps, dict):
        raise ValueError("Expected dictionary for small gaps options")

    small_gaps = dict([["enabled", False], ["gap_size", 0.2]] + list(small_gaps.items()))

    for k in range(len(diodes)):
        if jumps["enabled"]:
            diodes[k], _ = remove_jumps(
                t, diodes[k], jumpsize=jumps["size"], jumpduration=jumps["duration"]
            )

        if small_gaps["enabled"]:
            diodes[k] = interpolate_gaps(t, diodes[k], interp_gap=small_gaps["gap_size"])

    if isinstance(diode_distance, bool):
        diode_distance = dict(enabled=diode_distance)
    elif not isinstance(diode_distance, dict):
        raise ValueError("Expected dictionary for diode distance options")

    diode_distance = dict(
        [["enabled", False], ["threshold", 1.5]] + list(diode_distance.items())
    )

    if isinstance(missing_diode, bool):
        missing_diode = dict(enabled=missing_diode)
    elif not isinstance(missing_diode, dict):
        raise ValueError("Expected dictionary for missing diode options")

    missing_diode = dict(
        [["enabled", False], ["gap_size", 0.25]] + list(missing_diode.items())
    )

    if len(diodes) == 2:
        if diode_distance["enabled"]:
            diodes[0], diodes[1], _ = check_diode_distance(
                diodes[0], diodes[1], threshold=diode_distance["threshold"]
            )

        if missing_diode["enabled"]:
            diodes[0], diodes[1] = interpolate_hd(
                t, diodes[0], diodes[1], interp_gap=missing_diode["gap_size"]
            )

    if isinstance(large_gaps, bool):
        large_gaps = dict(enabled=large_gaps)
    elif not isinstance(large_gaps, dict):
        raise ValueError("Expected dictionary for large gaps options")

    large_gaps = dict([["enabled", False], ["gap_size", 0.5]] + list(large_gaps.items()))

    if large_gaps["enabled"]:
        for k in range(len(diodes)):
            diodes[k] = interpolate_gaps(t, diodes[k], interp_gap=large_gaps["gap_size"])

    if converted:
        diodes = diodes[0]

    return diodes
