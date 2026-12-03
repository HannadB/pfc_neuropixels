"""
==================================================================================
Kernel density based rate map (:mod:`fklab.ratemap.kernel_density_based_rate_map`)
==================================================================================

.. currentmodule:: fklab.ratemap.kernel_density_based_rate_map


"""
import warnings

import numpy as np
import scipy.integrate

import fklab.events
import fklab.segments
from .utilities import _prepare_event_data
from .utilities import compute_variable_at_times

# try:
#     import compressed_kde as kde
# except ImportError:
#     try:
#         import fklab.decode as kde
#     except ImportError:
#         raise ModuleNotFoundError(name="compressed_kde")

#     warnings.warn(
#         "the old deprecated package of the decoding lib is used. "
#         "Consider removing this one and install instead the py-compressed-kde package."
#     )

__all__ = [
    "ratemap",
    "linear_1d_tuning",
    "linear_2d_tuning",
    "local_integral",
    "directional_tuning",
    "vector_tuning",
    "joint_event_correlation_map",
]


def ratemap(
    *eventdata,
    stimdata=None,
    kernel=None,
    samplegrid=None,
    stimduration=1.0,
    extra_space=None,
    extra_grid=None,
    compression=1.0
):
    """Compute event rate map.

    .. note:: The kernel Space and Grid objects need to be defined by the user
              outside this function. For common use cases (e.g. 2d spatial
              rate map, 1d directional rate map), specialized functions
              (e.g. linear_1d_tuning, etc.) provide a more convenient interface
              to the user and will construct the Space and Grid objects
              internally.

    Parameters
    ----------
    \*eventdata : (n,d) arrays
        Arrays of d-dimensional stimulus at event times. Used to compute
        density estimate of event count as a function of stimulus.
        Stimulus dimensions should come before extra non-stimulus dimensions.
    stimdata : (m,s) array
        Array of s-dimensional stimulus samples used to compute density
        estimate of stimulus occupancy. If s<d, then the `extra_space`
        and `extra_grid` arguments must be specified. The stimulus
        occupancy is broadcast along the remaining dimensions.
    kernel : kde.Space instance
        Description of the d-dimensional space and smoothing kernel.
    samplegrid : kde.Grid instance
    stimduration : scalar
        Duration of stimulus sample (in seconds).
    extra_space : Space object
        Space for the extra (non-stimulus) dimensions.
    extra_grid :
        Sampling grid for the exra (non-stimulus) dimensions.
    compression : scalar
        Compression level for kernel density estimation.

    Returns
    -------
    event_rate : sequence of arrays
        Event rate computed over the sample grid in Hz.
    eventcount_density : sequence of arrays
        Number of events per unit of stimulus space (e.g. cm^2). Note: to get
        actual event count a particular stimulus region, you will have to
        perform (local) integration.
    occupancy_density : array
        Stimulus occupancy (in seconds) per unit of stimulus space (e.g. cm^2).
        Note: to get actual occupancy a particular stimulus region, you will
        have to perform (local) integration.

    """

    # CHECK ARGUMENTS

    if len(eventdata) == 0:
        raise ValueError("Please provide at least one eventdata array.")

    eventdata = [np.atleast_1d(x) for x in eventdata]
    eventdata = [x[:, None] if x.ndim == 1 else x for x in eventdata]

    if any([x.ndim > 2 for x in eventdata]):
        raise ValueError("Expecting 1d or 2d event data arrays.")

    if stimdata is None:
        raise ValueError("Please provide stimulus array.")

    stimdata = np.atleast_1d(stimdata)

    if stimdata.ndim == 1:
        stimdata = stimdata[:, None]
    elif stimdata.ndim > 2:
        raise ValueError("Expecting 1d or 2d stimulus array.")

    if kernel is None or not isinstance(kernel, kde.Space):
        raise ValueError("Kernel is not a valid kde.Space instance.")

    if samplegrid is None or not isinstance(samplegrid, kde.Grid):
        raise ValueError("Samplegrid is not a valid kde.Grid instance.")

    nd_event = eventdata[0].shape[1]
    if not all([x.shape[1] == nd_event for x in eventdata]):
        raise ValueError("Inconsistent number of dimensions in event data arrays.")

    nd_stim = stimdata.shape[1]

    if nd_event > nd_stim:
        if extra_space is None or extra_grid is None:
            raise ValueError(
                "extra_space and extra_grid arguments need to be specified when there are extra (non-stimulus) dimensions."
            )
        elif not isinstance(extra_space, kde.Space):
            raise ValueError("extra_space is not a valid kde.Space instance.")
        if not isinstance(extra_grid, kde.Grid):
            raise ValueError("extra_grid is not a valid kde.Grid instance.")
        if nd_event != kernel.ndim + extra_space.ndim:
            raise ValueError(
                "Expected {} total number of dimension, but got {}+{}.".format(
                    nd_event, kernel.ndim, extra_space.ndim
                )
            )
        if nd_stim != kernel.ndim:
            raise ValueError(
                "Number of kernel dimensions does not equal number of stimulus dimensions."
            )
        if samplegrid.ndim != kernel.ndim:
            raise ValueError(
                "Number of sample grid dimensions does not equal number of stimulus dimensions."
            )
        if extra_grid.ndim != extra_space.ndim:
            raise ValueError(
                "Number of extra grid dimensions does not equal number of eaxtra space dimensions."
            )
    elif nd_event == nd_stim:
        if not extra_space is None or not extra_grid is None:
            raise ValueError(
                "extra_space and extra_grid arguments should only be specified when there are extra (non-stimulus) dimensions."
            )
        if kernel.ndim != nd_event:
            raise ValueError(
                "Number of kernel space dimensions does not equal number of dimensions of eventdata and stimdata."
            )
        if samplegrid.ndim != nd_event:
            raise ValueError(
                "Number of grid dimensions does not equal number of dimensions of eventdata and stimdata."
            )
    else:
        raise ValueError(
            "Number of stimulus dimensions is higher than number of event dimensions."
        )

    # END CHECK ARGUMENTS

    # remove NaNs
    stimdata = stimdata[np.isfinite(stimdata).all(axis=1)]
    eventdata = [x[np.isfinite(x).all(axis=1)] for x in eventdata]

    # compute occupancy density
    kde_stim = kde.Mixture(kernel, compression)
    kde_stim.merge(stimdata)
    occupancy_density = stimdata.shape[0] * stimduration * kde_stim.evaluate(samplegrid)

    # reshape
    if nd_event > nd_stim:
        occupancy_density = np.expand_dims(
            occupancy_density, tuple(range(nd_stim, nd_event))
        )

    # compute event count densities
    eventcount_density = []
    if nd_event == nd_stim:
        event_space = kernel
        event_grid = samplegrid
    else:
        event_space = kde.MultiSpace([kernel, extra_space])
        event_grid = event_space.grid([samplegrid, extra_grid])

    for x in eventdata:
        kde_event = kde.Mixture(event_space, compression)
        kde_event.merge(x)
        eventcount_density.append(x.shape[0] * kde_event.evaluate(event_grid))

    # TODO
    # once the enhanced support for validity data lands in the repo
    # we should be able to set the densities at invalid gridpoints
    # to NaN here.

    # compute rate map
    with np.errstate(divide="ignore", invalid="ignore"):
        event_rate = [x / occupancy_density for x in eventcount_density]

    return event_rate, eventcount_density, occupancy_density


def local_integral(data, size=1, dx=1, axis=None):
    """Compute local integral of sampled data.

    Parameters
    ----------
    data : array
    size : int, (ndim,) array-like
        Half size of the local integration window. The total window spans [-size:size] around each data point.
    dx : scalar or (ndim,) array-like
        Spacing between samples along each dimension. If a scalar, then it is
        applied to all dimensions.
    axis : int or tuple of ints
        Specifies the axes along which local integration will be performed.

    Returns
    -------
    data : array

    """
    # check axis argument
    if axis is None:
        axis = tuple(range(data.ndim))
    elif not isinstance(axis, (tuple, list, np.ndarray)):
        axis = (axis,)

    axis = np.unique(np.asarray(axis, dtype=int).ravel())

    if np.any(axis < 0) or np.any(axis >= data.ndim):
        raise ValueError("Invalid axis specified.")

    # check dx and size arguments
    dx = np.atleast_1d(dx).ravel()

    if len(dx) == 1:
        dx = np.ones(len(axis)) * dx

    if len(dx) != len(axis):
        raise ValueError("Number of elements in dx does not equal length of axis.")

    size = np.atleast_1d(size).ravel()

    if len(size) == 1:
        size = np.full(len(axis), int(size))

    if len(size) != len(axis):
        raise ValueError("Number of elements in size does not equal length of axis.")

    # pad data array with zeros
    pad_size = [(0, 0)] * data.ndim
    for d, sz in zip(axis, size):
        pad_size[d] = (sz, sz)
    data = np.pad(data, pad_size, mode="constant")

    # loop through each data dimension
    for d, delta, sz in zip(axis, dx, size):
        # integrate
        data = scipy.integrate.cumtrapz(data, dx=delta, axis=d, initial=0)
        # compute local integral for window in this dimension
        data = (
            data[(slice(None),) * d + (slice(2 * sz, None),)]
            - data[(slice(None),) * d + (slice(0, -2 * sz or None),)]
        )

    return data


def linear_1d_tuning(
    *events,
    x,
    t=None,
    grid=51,
    bandwidth=5.0,
    dt=None,
    compression=1.0,
    gap=None,
    segments=None,
    kernel="gaussian"
):
    """Compute 1D spatial tuning curves.

    Parameters
    ----------
    \*events : (n,) arrays
        One or more arrays with event times.
    x : (m,) array or (m,...) array
        Position data.
    t : (m,) array, optional
        Array with timestamps for each position in x.
    grid : int or array_like, optional
        Locations at which to compute the spatial rate map. If int, the number
        of grid coordinates.
    bandwidth : scalar
        Bandwidth for smoothing kernel.
    dt : float
        The duration of a single position sample in x. If not provided,
        it will be computed as np.nanmin(np.diff(t)). Note that if t and x
        do not contain positions sampled at a regular time interval, than you
        must provide dt.
    compression : float
        Compression level for kernel density estimation. A value of zero means
        no compression. Values above 1.5 are discouraged, as the compression
        will distort the results.
    gap : float
        For determining the position at event times, gap will set the maximum
        time interval between the event time and the nearest available
        position. By default, gap is set to 1.5 times dt, such that no
        interpolation is performed across even the smallest gaps.
    segments : (n,2) array-like
        Time segments for selection of events and location data.
    kernel : {'gaussian','epanechnikov' or 'box'}
        The smoothing kernel used for density estimation.

    Returns
    -------
    rate : list of 1d arrays
    eventcount : list of 1d arrays
    occupancy : 1d array
    grid : 1d array

    """
    # CHECK ARGUMENTS

    # events
    events = [np.atleast_1d(x) for x in events]
    if any([x.ndim != 1 for x in events]):
        raise ValueError("Expecting 1d event arrays.")

    # x
    x = np.atleast_1d(x)

    npos = len(x)

    # t and dt
    if t is None:
        dt = 1.0 if dt is None else float(dt)
        t = np.arange(npos) * dt
    else:
        t = np.atleast_1d(t)
        if t.ndim != 1:
            raise ValueError("Expecting 1d time vector for position samples.")
        dt = np.nanmin(np.diff(t)) if dt is None else float(dt)

    # grid
    if isinstance(grid, int):
        grid = np.linspace(np.nanmin(x), np.nanmax(x), grid)
    else:
        grid = np.atleast_1d(grid).ravel()

    # gap
    gap = 1.5 * dt if gap is None else float(gap)

    # segments
    if not segments is None:
        segments = fklab.segments.check_segments(segments)

    # kernel
    if kernel == "gaussian":
        kernel = kde.GaussianKernel(4.0)
    elif kernel == "epanechnikov":
        kernel = kde.EpanechnikovKernel()
    elif kernel == "box":
        kernel = kde.BoxKernel()
    else:
        raise ValueError("Kernel should be one of 'gaussian', 'epanechnikov' or 'box'.")

    # END CHECK ARGUMENTS

    event_x, x = _prepare_event_data(events, x, t, 1, gap=gap, segments=segments)

    # construct kernel space
    space = kde.EuclideanSpace(["x"], kernel, bandwidth)

    # construct grid
    samplegrid = space.grid([grid])

    # compute rate map
    rate, eventcount, occupancy = ratemap(
        *event_x,
        stimdata=x,
        kernel=space,
        samplegrid=samplegrid,
        stimduration=dt,
        compression=compression
    )

    return rate, eventcount, occupancy, grid


def linear_2d_tuning(
    *events,
    xy,
    t=None,
    grid=51,
    bandwidth=5.0,
    dt=None,
    valid=None,
    compression=1.0,
    gap=None,
    segments=None,
    kernel="gaussian"
):
    """Compute 2D spatial tuning curves.

    Parameters
    ----------
    *events : (n,) arrays
        One or more arrays with event times.
    xy : (m,2) array or (m,...,2) array
        Position data.
    t : (m,) array, optional
        Array with timestamps for each position in xy.
    grid : int or array_like or [int, int] or [array, array], optional
        Locations at which to compute the spatial rate map. If int, the number
        of grid coordinates for both x and y dimension.
        If array-like, the grid coordinates for the x and y dimensions.
        If [int, int], [array, array],[int, array] or [array, int], the
        (number of) grid coordinates is specified separately for x and y
        dimensions.
    bandwidth : scalar or (2,) array-like
        Bandwidth for smoothing kernel.
    dt : float
        The duration of a single (x,y) position sample in xy. If not provided,
        it will be computed as np.nanmin(np.diff(t)). Note that if t and xy
        do not contain positions sampled at a regular time interval, than you
        must provide dt.
    valid : 1d or 2d array, or Callable
        Set which grid coordinates are valid. The rates at invalid grid
        coordinates are not computed and set to NaN instead. If an 1d array is
        given, its length should equal the total number of grid coordinates.
        If a 2d array is given, its shape should match the grid shape.
        If a callable is given, then it should accept the x and y coordinates as
        two arguments and return an 1d array with True/False for each coordinate.
    compression : float
        Compression level for kernel density estimation. A value of zero means
        no compression. Values above 1.5 are discouraged, as the compression
        will distort the results.
    gap : float
        For determining the position at event times, gap will set the maximum
        time interval between the event time and the nearest available
        position. By default, gap is set to 1.5 times dt, such that no
        interpolation is performed across even the smallest gaps.
    segments : (n,2) array-like
        Time segments for selection of events and location data.
    kernel : 'gaussian','epanechnikov' or 'box'
        The smoothing kernel used for density estimation.

    Returns
    -------
    rate : list of 2d masked arrays
    eventcount : list of 2d masked arrays
    occupancy : 2d masked array
    grid : list of 1d arrays

    """
    # CHECK ARGUMENTS

    # events
    events = [np.atleast_1d(x) for x in events]
    if any([x.ndim != 1 for x in events]):
        raise ValueError("Expecting 1d event arrays.")

    # xy
    ndim = 2
    xy = np.atleast_2d(xy)
    if xy.shape[-1] != ndim:
        raise ValueError("Expecting (m,2) xy array or (m,...,2) xy array.")

    npos = xy.shape[0]

    # t and dt
    if t is None:
        dt = 1.0 if dt is None else float(dt)
        t = np.arange(npos) * dt
    else:
        t = np.atleast_1d(t)
        if t.ndim != 1:
            raise ValueError("Expecting 1d time vector for position samples.")
        dt = np.nanmin(np.diff(t)) if dt is None else float(dt)

    # grid
    if isinstance(grid, int):
        grid = [grid] * ndim

    try:
        nelements = len(grid)
    except TypeError:
        raise ValueError("Incorrect grid specification.")

    if nelements == ndim:
        samplegrid = []
        for k, g in enumerate(grid):
            if isinstance(g, int):
                samplegrid.append(
                    np.linspace(np.nanmin(xy[:, k]), np.nanmax(xy[:, k]), g)
                )
            else:
                samplegrid.append(np.atleast_1d(g).ravel())

    else:
        samplegrid = [np.atleast_1d(grid).ravel()] * ndim

    grid = samplegrid

    gridshape = tuple([len(x) for x in grid])
    gridsize = np.prod(gridshape)

    # bandwidth
    if isinstance(bandwidth, (int, float)):
        bandwidth = [bandwidth] * ndim
    else:
        bandwidth = np.atleast_1d(bandwidth).ravel()
        if len(bandwidth) != ndim:
            raise ValueError(
                "Expecting scalar or (2,) array-like for bandwidth parameter."
            )

    # valid
    if callable(valid):
        xx, yy = np.meshgrid(*grid, indexing="ij")
        valid = valid(xx, yy)
    elif not valid is None:
        valid = np.atleast_1d(valid).astype(dtype=np.bool)

    if (
        not valid is None
        and (valid.shape != gridshape or (valid.ndim == 1 and len(valid) != gridsize))
        and len(valid) != 0
    ):
        raise ValueError(
            "Incorrect shape of validity array. Expecting {} array".format(gridshape)
        )

    # gap
    gap = 1.5 * dt if gap is None else float(gap)

    # segments
    if not segments is None:
        segments = fklab.segments.check_segments(segments)

    # kernel
    if kernel == "gaussian":
        kernel = kde.GaussianKernel(4.0)
    elif kernel == "epanechnikov":
        kernel = kde.EpanechnikovKernel()
    elif kernel == "box":
        kernel = kde.BoxKernel()
    else:
        raise ValueError("Kernel should be one of 'gaussian', 'epanechnikov' or 'box'.")

    # END CHECK ARGUMENTS

    event_xy, xy = _prepare_event_data(events, xy, t, ndim, gap=gap, segments=segments)

    # construct kernel space
    space = kde.EuclideanSpace(
        ["dim{}".format(x) for x in range(ndim)], kernel, bandwidth
    )

    # construct grid
    samplegrid = space.grid(grid, [] if valid is None else valid)

    # compute rate map
    rate, eventcount, occupancy = ratemap(
        *event_xy,
        stimdata=xy,
        kernel=space,
        samplegrid=samplegrid,
        stimduration=dt,
        compression=compression
    )

    # TODO
    # once the enhanced support for validity data lands in the repo
    # we should be able to move the code below to ratemap_kde
    # because validity data can be obtained directly from the grid instance
    if not valid is None:
        for k in rate:
            k[~valid] = np.nan

        for k in eventcount:
            k[~valid] = np.nan

        occupancy[~valid] = np.nan

        valid = ~valid
        rate = [np.ma.masked_array(k, valid) for k in rate]
        eventcount = [np.ma.masked_array(k, valid) for k in eventcount]
        occupancy = np.ma.masked_array(occupancy, valid)

    return rate, eventcount, occupancy, grid


def directional_tuning(
    *events,
    direction,
    t=None,
    dt=None,
    kappa=5.0,
    npoints=100,
    offset=0.0,
    compression=0.5,
    gap=None,
    segments=None
):
    """Compute directional tuning curves.

    Parameters
    ----------

    \*events : (n,) arrays
        One or more arrays with event times.
    direction : (m,) array or (m,...) array
        Directional data (in radians).
    t : (m,) array, optional
        Array with timestamps for each sample in direction.
    dt : float
        The duration of a single sample in direction.
        If not provided, it will be computed as np.nanmin(np.diff(t)).
        Note that if t and direction do not contain directions sampled
        at a regular time interval, than you must provide dt.
    kappa : float
        Concentration parameter of the Von Mises smoothing kernel.
    npoints : int
        Number of sample points that span the full circle.
    offset: float
        Offset added to the sample points. Sample points are computed as:
        offset + 2*np.pi\*np.arange(npoints)/npoints.
    compression : float
        Compression level for kernel density estimation. A value of zero means
        no compression. Values above 1.5 are discouraged, as the compression
        will distort the results.
    gap : float
        For determining the direction at event times, gap will set the
        maximum time interval between the event time and the nearest available
        direction. By default, it is set to 1.5 times dt, such that no
        interpolation is performed across even the smallest gaps.
    segments : (n,2) array-like
        Time segments for selection of events and location data.

    Returns
    -------
    rate : list of 1d arrays
    eventcount : list of 1d arrays
    occupancy : 1d array
    grid : 1d array

    """

    # CHECK ARGUMENTS

    # events
    events = [np.atleast_1d(x) for x in events]
    if any([x.ndim != 1 for x in events]):
        raise ValueError("Expecting 1d event arrays.")

    # direction
    direction = np.atleast_1d(direction)

    ndir = len(direction)

    # t and dt
    if t is None:
        dt = 1.0 if dt is None else float(dt)
        t = np.arange(ndir) * dt
    else:
        t = np.atleast_1d(t)
        if t.ndim != 1:
            raise ValueError("Expecting 1d time vector for direction samples.")
        dt = np.nanmin(np.diff(t)) if dt is None else float(dt)

    # gap
    gap = 1.5 * dt if gap is None else float(gap)

    # segments
    if not segments is None:
        segments = fklab.segments.check_segments(segments)

    # END CHECK ARGUMENTS

    event_direction, direction = _prepare_event_data(
        events, direction, t, 1, gap=gap, segments=segments
    )

    # construct kernel space
    space = kde.CircularSpace("direction", kappa)

    # construct grid
    grid = space.grid(npoints, offset)
    samplegrid = grid.points().ravel()

    rate, eventcount, occupancy = ratemap(
        *event_direction,
        stimdata=direction,
        kernel=space,
        samplegrid=grid,
        stimduration=dt,
        compression=compression
    )

    return rate, eventcount, occupancy, samplegrid


def vector_tuning(
    *events,
    vectors,
    t=None,
    dt=None,
    kappa=5.0,
    npoints=100,
    offset=0.0,
    grid=51,
    bandwidth=5.0,
    kernel="gaussian",
    compression=0.5,
    gap=None,
    segments=None
):
    """Compute vector (direction and magnitude) tuning curves.

    Parameters
    ----------

    \*events : (n,) arrays
        One or more arrays with event times.
    vectors : real (m,...,2) array or complex (m,...) array
        Array of vectors. If a real-number array, the last axis of the
        array should have length 2, with vectors[...,0] representing
        magnitude and vectors[...,1] representing angle.
        If a complex array, the magnitude and angle are computed using
        np.abs and np.angle.
    t : (m,) array, optional
        Array with timestamps for each sample in vectors.
    dt : float
        The duration of a single sample in vectors. If not provided,
        it will be computed as np.nanmin(np.diff(t)). Note that if t and
        vectors do not contain positions sampled at a regular time interval,
        than you must provide dt.
    kappa : float
        Concentration parameter of the Von Mises smoothing kernel for the
        vector angle.
    npoints : int
        Number of sample points for the vector angle. The sample points will
        span the full circle.
    offset: float
        Offset added to the angular sample points. Sample points are computed
        as: offset + 2\*np.pi\*np.arange(npoints)/npoints.
    grid : int or array_like, optional
        Locations at which to sample the vector magnitude. If int, the number
        of grid coordinates.
    bandwidth : scalar
        Bandwidth of smoothing kernel for vector magnitude.
    kernel : 'gaussian','epanechnikov' or 'box'
        The smoothing kernel used for density estimation of vector magnitude.
    compression : float
        Compression level for kernel density estimation. A value of zero means
        no compression. Values above 1.5 are discouraged, as the compression
        will distort the results.
    gap : float
        For determining the vectors at event times, gap will set the maximum
        time interval between the event time and the nearest available
        vector. By default, gap is set to 1.5 times dt such that no
        interpolation is performed across even the smallest gaps.
    segments : (n,2) array-like
        Time segments for selection of events and location data.

    Returns
    -------
    rate : list of 2d arrays
    eventcount : list of 2d arrays
    occupancy : 2d array
    grid : list of 1d arrays

    """

    # CHECK ARGUMENTS

    # events
    events = [np.atleast_1d(x) for x in events]
    if any([x.ndim != 1 for x in events]):
        raise ValueError("Expecting 1d event arrays.")

    # vectors
    vectors = np.atleast_1d(vectors)
    # vectors should be either (m,...,2) real object
    # or (m,...) complex object
    if np.isrealobj(vectors) and (vectors.ndim < 2 or vectors.shape[-1] != 2):
        raise ValueError("Expecting (m,...,2) real array or (m,...) complex array.")

    if np.iscomplexobj(vectors):
        # construct (m,...,2) real array with magnitude and angle
        vectors = np.stack([np.abs(vectors), np.angle(vectors)], axis=-1)

    nvec = vectors.shape[0]

    # t and dt
    if t is None:
        dt = 1.0 if dt is None else float(dt)
        t = np.arange(nvec) * dt
    else:
        t = np.atleast_1d(t)
        if t.ndim != 1:
            raise ValueError("Expecting 1d time vector for vector samples.")
        dt = np.nanmin(np.diff(t)) if dt is None else float(dt)

    # grid
    if isinstance(grid, int):
        grid = np.linspace(np.nanmin(vectors[:, 0]), np.nanmax(vectors[:, 0]), grid)
    else:
        grid = np.atleast_1d(grid).ravel()

    # kernel
    if kernel == "gaussian":
        kernel = kde.GaussianKernel(4.0)
    elif kernel == "epanechnikov":
        kernel = kde.EpanechnikovKernel()
    elif kernel == "box":
        kernel = kde.BoxKernel()
    else:
        raise ValueError("Kernel should be one of 'gaussian', 'epanechnikov' or 'box'.")

    # gap
    gap = 1.5 * dt if gap is None else float(gap)

    # segments
    if not segments is None:
        segments = fklab.segments.check_segments(segments)

    # END CHECK ARGUMENTS

    event_vectors, vectors = _prepare_event_data(
        events, vectors, t, 2, gap=gap, segments=segments
    )

    # construct kernel space for magnitude
    magnitude_space = kde.EuclideanSpace(["magnitude"], kernel, bandwidth)

    # construct grid
    magnitude_grid = magnitude_space.grid([grid])

    # construct kernel space for angle
    angle_space = kde.CircularSpace("angle", kappa)

    # construct grid
    angle_grid = angle_space.grid(npoints, offset)

    space = kde.MultiSpace([magnitude_space, angle_space])
    grid = space.grid([magnitude_grid, angle_grid])

    rate, eventcount, occupancy = ratemap(
        *event_vectors,
        stimdata=vectors,
        kernel=space,
        samplegrid=grid,
        stimduration=dt,
        compression=compression
    )

    samplegrid = [magnitude_grid.points().ravel(), angle_grid.points().ravel()]

    return rate, eventcount, occupancy, samplegrid


def joint_event_correlation_map(
    events,
    reference=None,
    var_t=None,
    var=None,
    segments=None,
    minlag=-0.5,
    maxlag=0.5,
    var_bw=1.0,
    var_grid=51,
    lag_bw=0.02,
    lag_grid=51,
    stimduration=1.0,
    compression=1.0,
    **kwargs
):
    """Joint temporal and variable rate map.

    Parameters
    ----------
    events : 1d array
        vector of sorted event times (in seconds)
    reference : 1d array, optional
        vector of sorted reference event times (in seconds). If not provided,
        then events are used as a reference.
    var_t : 1d array
        time vector for variable
    var : array
        variable array, can be 2-dimensional, but first dimension must be time.
    segments : (n,2) array or Segment, optional
        array of time segment start and end times
    minlag, maxlag : float
        minimum and maximum lag times
    var_bw : scalar, sequence of scalars or Space object
        Bandwidth for variable dimensions (assuming EuclideanSpace) or a custom
        Space object.
    var_grid : int, sequence of ints, 1d array, sequence of 1d arrays or Grid object
        Sample points for variake at which to evaluate rate map.
    lag_bw : scalar or Space object
        Either a scalar bandwidth for the lag kernel (assuming EuclideanSpace) or a
        custom Space object.
    lag_grid : int, 1d array or Grid object
        Lags at which to evaluate joint rate map.
    stimduration : float
        The duration of a single sample in `var` array.
    compression : float
        Compression level for compressed kernel-density estimation.
    **kwargs :
        Extra keyword arguments for `joint_event_correlation` function.

    Returns
    -------
    event_rate
    eventcount_density
    occupancy_density
    lag_grid
    var_grid

    """
    rel_t, event_var, nvalid = fklab.events.joint_event_correlation(
        events,
        var_t=var_t,
        var=var,
        minlag=minlag,
        maxlag=maxlag,
        segments=segments,
        **kwargs
    )

    if var.ndim == 1:
        var = var[:, None]

    if isinstance(var_bw, (float, int)):
        var_bw = [var_bw] * var.shape[1]
    if not isinstance(var_bw, kde.Space):
        var_bw = kde.EuclideanSpace(
            ["var{k}" for k in range(var.shape[1])], bandwidth=var_bw
        )

    if var_grid is None:
        var_grid = 51
    if isinstance(var_grid, (int, np.ndarray)):
        var_grid = [var_grid] * var.shape[1]
    if isinstance(var_grid, (tuple, list)):
        if len(var_grid) != var.shape[1]:
            raise ValueError("Expecting {} variable grids".format(var.shape[1]))
        if all([isinstance(k, int) for k in var_grid]):
            var_grid = [
                np.linspace(np.min(var[:, k]), np.max(var[:, k]), v)
                for k, v in enumerate(var_grid)
            ]
        elif not all([isinstance(k, np.ndarray) and k.ndim == 1 for k in var_grid]):
            raise ValueError("Invalid variable grids.")
    if not isinstance(var_grid, kde.Grid):
        var_grid = var_bw.grid(var_grid)

    if not isinstance(lag_bw, kde.Space):
        lag_bw = kde.EuclideanSpace(["lag"], bandwidth=[lag_bw])

    if lag_grid is None:
        lag_grid = 51
    if isinstance(lag_grid, int):
        lag_grid = np.linspace(minlag, maxlag, lag_grid)
    if not isinstance(lag_grid, kde.Grid):
        lag_grid = lag_bw.grid([np.asarray(lag_grid)])

    event_rate, eventcount_density, occupancy_density = ratemap(
        np.column_stack([event_var, rel_t]),
        stimdata=var[fklab.segments.segment_contains(segments, var_t)[0]],
        kernel=var_bw,
        samplegrid=var_grid,
        stimduration=stimduration,
        extra_space=lag_bw,
        extra_grid=lag_grid,
        compression=compression,
    )

    return event_rate, eventcount_density, occupancy_density, lag_grid, var_grid
