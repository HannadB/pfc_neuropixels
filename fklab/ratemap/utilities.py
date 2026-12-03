"""
==========================================
Utilities (:mod:`fklab.ratemap.utilities`)
==========================================

.. currentmodule:: fklab.ratemap.utilities

Utilities function for the rate maps


"""
import numpy as np

import fklab.segments
import fklab.statistics.circular as circ

__all__ = [
    "in_circle",
    "in_rectangle",
    "in_shape",
    "find_nearest_index",
    "compute_variable_at_times",
    "egocentric_coordinates",
]


def in_circle(radius=50, center=None):
    """ A factory function that generates functions to test if (x,y) coordinates fall within a circle.

    This function is used to determine if bins or grid points for computing rate maps are valid.

    Parameters
    ----------
    radius : float
    center : tuple of two float, optional
        circle center coordinates. default (0, 0).

    Returns
    -------
    function

    """

    if center is None:
        center = np.zeros(2)

    def fcn(x, y):
        return ((x - center[0]) ** 2 + (y - center[1]) ** 2) < radius ** 2

    return fcn


def in_rectangle(width: float, height: float = None, center=None, rotate: float = None):
    """A factory function that generates functions to test if (x,y) coordinates fall within a rectangle.

    This function is used to determine if bins or grid points for computing rate maps are valid.

    Parameters
    ----------
    width : float
    height : float, optional
        default equals to width.
    center : tuple of two float, optional
        rectangle center coordinates. default (0, 0).
    rotate : float, optional
        rotate radians. default 0.0.

    Returns
    -------
    function

    """
    if height is None:
        height = width

    if center is None:
        center = np.zeros(2)

    if rotate is None:

        def fcn(x, y):
            return np.logical_and(
                np.abs(x - center[0]) < width / 2, np.abs(y - center[1]) < height / 2
            )

    else:
        # use -rotate to make sure it work as same as fklab.geometry.shapes.rectangle
        # if we use the same arguments to create a rectangle instance and call rectangle.contain().
        cos = np.cos(-rotate)
        sin = np.sin(-rotate)

        def fcn(x, y):
            dx = x - center[0]
            dy = y - center[1]
            dx, dy = cos * dx - sin * dy, sin * dx + cos * dy
            return np.logical_and(np.abs(dx) < width / 2, np.abs(dy) < height / 2)

    return fcn


def _in_shape(shape):
    """Wrap fklab.geometry.shapes.shape into valid function

    Parameters
    ----------
    shape : fklab.geometry.shapes.shape

    Returns
    -------

    """

    def fun(x, y):
        if isinstance(x, np.ndarray):
            _shape = x.shape
            ret = shape.contains(np.column_stack([x.ravel(), y.ravel()]))
            if isinstance(ret, bool):
                ret = np.ones_like(x, dtype=bool) if ret else np.zeros_like(x, dtype=bool)
            else:
                ret = ret.reshape(_shape)
        else:
            ret = shape.contains(np.column_stack([x, y]))
        return ret

    return fun


def in_shape(*shape_fun):
    """A factory function to combine `in_circle`, `in_rectangle` and `fklab.geometry.shapes`.

    >>> from fklab.geometry.shapes import rectangle
    >>> in_maze = in_shape(
    ...     in_circle(10),
    ...     in_rectangle(30, 5, center=(20, 0)),
    ...     rectangle(center=(30, 30), size=20, orientation=1)
    ... )

    Parameters
    ----------
    shape_fun : callable or shape

    Returns
    -------
    function

    """
    from fklab.geometry.shapes import shape as Shape, solid as Solid

    if len(shape_fun) == 0:
        # empty shape_fun, always return False
        return lambda x, y: np.zeros_like(x, dtype=bool)

    elif len(shape_fun) == 1:
        # 1 element in shape_fun, return itself.
        f = shape_fun[0]
        if isinstance(f, Solid):
            return _in_shape(f)
        elif isinstance(f, Shape):
            return lambda x, y: np.zeros_like(x, dtype=bool)
        elif callable(f):
            return f
        else:
            raise TypeError

    # more than 1 element in shape_fun

    # type check
    shape_fun = list(shape_fun)
    for i in range(len(shape_fun)):
        f = shape_fun[i]
        if isinstance(f, Solid):
            shape_fun[i] = _in_shape(f)
        elif isinstance(f, Shape):
            # always not in the shape
            return lambda x, y: np.zeros_like(x, dtype=bool)
        elif callable(f):
            pass
        else:
            raise TypeError()

    def fcn(x, y):
        return np.logical_or.reduce([
            f(x, y) for f in shape_fun
        ])

    return fcn


def find_nearest_index(array, values):
    """Find the indices of array elements closest to given values.

    Parameters
    ----------
    array : (n,) array
    values : (m,) array

    Returns
    -------
    indices : (m,) array

    """
    # make sure array is a numpy array
    array = np.asarray(array)
    if array.ndim != 1 or len(array) == 0:
        raise ValueError("Expecting non-empty 1d array.")

    values = np.asarray(values)
    if values.ndim != 1:
        raise ValueError("Expecting 1d values array.")

    # get insert positions
    idx = np.searchsorted(array, values, side="left")

    # find indexes where previous index is closer
    prev_idx_is_less = (idx == len(array)) | (
        np.fabs(values - array[np.maximum(idx - 1, 0)])
        < np.fabs(values - array[np.minimum(idx, len(array) - 1)])
    )

    idx[prev_idx_is_less] -= 1

    return idx


def compute_variable_at_times(times, variable, var_t=None, gap=None, segments=None):
    """Compute the value of a variable at given times.

    Parameters
    ----------
    times : (n,) array-like
        Array of times at which to compute the variable values.
    variable : (m,...) array
        Array of time-varying variable values. Each row represent a single
        observation. Generally, variable is a (m,d) array, where each
        column represents one dimension of a d-dimensional vector. However,
        higher dimension variable arrays are supported.
    var_t : (m,) array-like
        Time vector for variable array. If not specified, will be set to
        np.arange(m).
    gap : float
        Maximum time gap that is acceptable for finding nearest variable value.
    segments : (k,2) array-like
        Only times that fall within the given segments are considered. For all
        other times, the variable values will be set to NaN.

    Returns
    -------
    event_variable : (n,d) array

    """

    times = np.asarray(times)

    if not segments is None:
        b = fklab.segments.segment_contains(segments, times)[0]
    else:
        b = np.ones(len(times))

    gap = np.inf if gap is None else float(gap)

    variable = np.atleast_1d(variable)

    if len(variable) == 0:
        raise ValueError("Variable cannot be empty.")

    if var_t is None:
        var_t = np.arange(variable.shape[0])
    else:
        var_t = np.atleast_1d(var_t)
        if var_t.ndim != 1 or len(var_t) != variable.shape[0]:
            raise ValueError("Variable time array has incorrect size.")

    idx = find_nearest_index(var_t, times)

    # filter out times that are too far away from nearest variable data
    b = np.logical_and(b, np.abs(var_t[idx] - times) < gap)

    shape = (len(times),) + variable.shape[1:]
    event_variable = np.full(shape, np.nan, dtype=variable.dtype)

    event_variable[b] = variable[idx[b]]

    return event_variable


def egocentric_coordinates(xy, hd, target, maxdistance=None):
    """Compute egocentric vector relative to boundaries and other targets.

    Parameters
    ----------
    xy : (n,2) array
        Array of (x,y) coordinates that represent the subject's position.
    hd : (n,) array
        Array of head directions of the subject.
    target : (m,2) array
        Array of target (x,y) coordinates.
    maxdistance : float
        All egocentric vectors with a distance larger than maxdistance
        will be set to NaN.

    Returns
    -------
    distance, angle : (n,m) arrays

    """

    vector = target[None, :, :] - xy[:, None, :]
    vector = vector[:, :, 0] + vector[:, :, 1] * 1.0j

    target_distance = np.abs(vector)
    target_angle = np.angle(vector)

    target_angle = circ.diff(hd[:, None], target_angle, directed=True)

    if not maxdistance is None:
        b = target_distance > maxdistance
        target_distance[b] = np.nan
        target_angle[b] = np.nan

    return target_distance, target_angle


def _prepare_event_data(
    events, variable, var_t, var_ndim, gap, segments, removenan=False
):
    # compute vectors at spike times
    event_var = [
        compute_variable_at_times(x, variable, var_t=var_t, gap=gap, segments=segments)
        for x in events
    ]

    # reshape
    event_var = [_reshape_to_nd(x, var_ndim) for x in event_var]

    # remove all NaNs and Infs
    if removenan:
        event_var = [
            x[np.all(np.isfinite(x), axis=tuple(range(1, x.ndim)))] for x in event_var
        ]

    # select all vectors within segments
    if not segments is None:
        b = fklab.segments.segment_contains(segments, var_t)[0]
        variable = variable[b]

    # reshape
    variable = _reshape_to_nd(variable, var_ndim)

    # remove all NaNs and Infs
    if removenan:
        variable = variable[
            np.all(np.isfinite(variable), axis=tuple(range(1, variable.ndim)))
        ]

    return event_var, variable


def _reshape_to_nd(x, nd):
    x = np.reshape(x, (np.prod(x.shape[: x.ndim - nd + 1]),) + x.shape[x.ndim - nd + 1:])
    return x
