"""

.. currentmodule:: fklab.behavior.simulation

Function for construct a test data in FKLab.

"""
import numpy as np

import fklab.statistics.circular as circ
from fklab.version._internal_version._version import __version__

__all__ = [
    "random_walk",
    "generate_trajectory",
    "circle_boundary",
    "rectangle_boundary",
    "points_on_circle_boundary",
    "points_on_rectangle_boundary",
    "custom_turn_function",
]


class random_walk:
    """Model for correlated random walk.

    Parameters
    ----------
    dt : float
        Time between steps.
    speed : float or callable
        The mean speed (in location units per second). The mean speed will
        internally be adjusted for the time step *dt*. At every step, a travel
        distance will be randomly drawn from a Rayleigh distribution with the
        mode equal to the (adjusted) mean speed. Note that *speed*>0.
        If *speed* is a callable, it should take two arguments: the distance
        to the nearest boundary and the angular deviation between the heading
        and the direction of the nearest boundary. The function should return
        a travel distance.
    turn : float or callable
        Roughly the number of turns per second, which determines how strongly
        the heading direction may change from step to step. Internally, it
        will be adjusted for the time step *dt*. At every time step, the
        heading direction will be changed by a random angle drawn from a
        Von Mises distribution with spread parameter kappa related to the
        inverse of turn**2.
        If *turn* is a callable, it should take two arguments: the distance
        to the nearest boundary and the angular deviation between the heading
        and the direction of the nearest boundary. The function should return
        an angular deviation from the current heading.
    boundary : callable
        A function that takes three arguments and returns both the distance to
        the nearest boundary and the angular deviation between the subject's
        heading and the direction of the nearest boundary. The input arguments
        are the x and y location of the subject in the environment and the
        heading direction of the subject.
    maxiter : int
        If the next step falls outside the boundary, then it is rejected and
        the algorithm draws additional random steps until one is found that
        can be accepted. The maximum number of tries is set by *maxiter*.

    """

    def __init__(self, dt=1.0, speed=1.0, turn=1.0, boundary=None, maxiter=100):

        self._dt = float(dt)

        if isinstance(speed, (int, float)):
            self._stepsize = lambda d, a: np.random.rayleigh(
                scale=speed * self._dt, size=1
            )
        else:
            self._stepsize = speed

        if isinstance(turn, (int, float)):
            kappa = 1.0 / ((turn * 2 * np.pi * self._dt) ** 2)
            self._stepangle = lambda d, a: np.random.vonmises(mu=0, kappa=kappa, size=1)
        else:
            self._stepangle = turn

        if boundary is None:
            boundary = lambda x, y, a: (np.inf, 0)

        self._boundary = boundary
        self._maxiter = int(maxiter)

    def sample(self, nsteps, xy0=None, angle0=0, t0=0):
        """Sample the trajectory model.

        Parameters
        ----------
        nsteps : int
            The number of steps to simulate
        xy0 : (2,) array-like
            The initial location of the subject
        angle0 : float
            The initial heading direction of the subject
        t0 : float
            The initial time point.

        Returns
        -------
        t, x, y : (nsteps+1,) array
            The time vector and simulated x,y locations. The first element of
            the vectors are equal to the initial conditions.
        angle : float
            The last heading direction

        """
        if xy0 is None:
            x0, y0 = 0.0, 0.0
        else:
            x0, y0 = xy0

        x = np.full(nsteps + 1, x0)
        y = np.full(nsteps + 1, y0)

        angle = angle0

        d, a = self._boundary(x0, y0, angle)

        if d < 0:
            raise ValueError("Initial location is outside boundary.")

        for k in range(1, nsteps + 1):

            niter = 0
            dnew = -1

            while dnew < 0:
                step = self._stepsize(d, a)
                angle = angle + self._stepangle(d, a)

                xnew = x[k - 1] + step * np.cos(angle)
                ynew = y[k - 1] + step * np.sin(angle)

                dnew, anew = self._boundary(xnew, ynew, angle)

                niter += 1

                if niter > self._maxiter:
                    raise ValueError("Maximum iterations reached.")

            d, a = dnew, anew

            x[k] = xnew
            y[k] = ynew

        return t0 + np.arange(len(x)) * self._dt, x, y, angle


def generate_trajectory(
    models, nsteps=100, transitions=None, batch=1, xy0=None, angle0=0.0, t0=0.0
):
    """Simulate movement trajectory.

    Parameters
    ----------
    models : model instance or list thereof
        Movement models with a sample method (see *random_walk* example)
    nsteps : int
        The number of steps to simulate
    transitions : (n,n) array
        Transition probabilities between the models. The diagonal represents
        the probability that the current model remains in effect. The off-
        diagonal values represent the probability that the model switches
        from row-index to column-index.
    batch : int
        The number of time steps that the model is kept constant. Switching
        of the model can only happen every *batch* time steps.
    xy0 : (2,) array-like
        The initial location of the subject
    angle0 : float
        The initial heading direction of the subject
    t0 : float
        The initial time point.

    Returns
    -------
    t, x, y : (nsteps+1,) array
        The time vector and simulated x,y locations. The first element of
        the vectors are equal to the initial conditions.
    angle : float
        The last heading direction
    model : (n,2) array
        For every model switch, the time of the switch and the new model

    """
    if not isinstance(models, (tuple, list)):
        models = [models]

    nmodels = len(models)

    if transitions is None:
        if nmodels > 1:
            transitions = np.full((nmodels, nmodels), (1 - 0.99) / (nmodels - 1))
            transitions[np.diag_indices(nmodels)] = np.full(nmodels, 0.99)
        else:
            transitions = np.ones((nmodels, nmodels))
    else:
        transitions = np.atleast_2d(transitions)
        if transitions.ndim > 2 or transitions.shape != (nmodels, nmodels):
            raise ValueError("Incorrect shape transitions array.")

        transitions = transitions / np.sum(transitions, axis=1, keepdims=True)

    nbatch = nsteps // batch

    t = np.zeros(nsteps + 1)
    x = np.zeros(nsteps + 1)
    y = np.zeros(nsteps + 1)

    idx = 0
    lastxy = xy0
    lastangle = angle0
    lasttime = t0

    # randomly pick starting model
    current_model = np.random.choice(np.arange(nmodels, dtype=np.int))

    m = []

    for b in range(nbatch):
        # select model
        new_model = np.random.choice(
            np.arange(nmodels, dtype=np.int), p=transitions[current_model]
        )

        if b == 1 or current_model != new_model:
            m.append([lasttime, new_model])

        current_model = new_model

        # sample model
        newt, newx, newy, lastangle = models[current_model].sample(
            batch, lastxy, lastangle, lasttime
        )

        t[idx : idx + batch + 1] = newt
        x[idx : idx + batch + 1] = newx
        y[idx : idx + batch + 1] = newy

        lastxy = [newx[-1], newy[-1]]
        lasttime = newt[-1]

        idx = idx + batch

    # m.append([lasttime, current_model])

    return t, x, y, lastangle, np.asarray(m)


def circle_boundary(radius=50.0):
    """Define a circular boundary.

    Parameters
    ----------
    radius : float
        Radius of the circular boundary

    Returns
    -------
    boundary : function
        Function that given the x, y location and heading direction of a
        subject, will return the distance and angular deviation to the
        nearest point on the circular boundary.

    """

    def boundary(x, y, angle):
        d = radius - np.sqrt(x ** 2 + y ** 2)
        a = circ.diff(angle, np.arctan2(y, x), directed=True)
        return d, a

    return boundary


def points_on_circle_boundary(n=100, radius=50):
    return np.column_stack(
        [
            radius * np.cos(np.arange(n) * 2 * np.pi / n),
            radius * np.sin(np.arange(n) * 2 * np.pi / n),
        ]
    )


def points_on_rectangle_boundary(n=25, width=100, height=100):
    points = np.column_stack(
        [
            np.concatenate(
                [
                    width * (-0.5 + np.arange(n) / n),
                    np.full(n, 0.5 * width),
                    width * (0.5 - np.arange(n) / n),
                    np.full(n, -0.5 * width),
                ]
            ),
            np.concatenate(
                [
                    np.full(n, 0.5 * height),
                    height * (0.5 - np.arange(n) / n),
                    np.full(n, -0.5 * height),
                    height * (-0.5 + np.arange(n) / n),
                ]
            ),
        ]
    )

    return points


def rectangle_boundary(width=100, height=100):
    """Define a rectangular boundary.

    Parameters
    ----------
    width : float
        Width of rectangular boundary
    height : float
        Height of rectangular boundary

    Returns
    -------
    boundary : function
        Function that given the x, y location and heading direction of a
        subject, will return the distance and angular deviation to the
        nearest point on the rectangular boundary.

    """

    def boundary(x, y, angle):

        dx = 0.5 * width - np.abs(x)
        dy = 0.5 * height - np.abs(y)
        d = np.minimum(dx, dy)

        if dx < dy:
            if x > 0:
                # closer to right side
                phi = 0
            else:
                # closer to left side
                phi = np.pi
        else:
            if y > 0:
                # closer to top side
                phi = 0.5 * np.pi
            else:
                # closer to bottom side
                phi = -0.5 * np.pi

        a = circ.diff(angle, phi, directed=True)
        return d, a

    return boundary


def custom_turn_function(maxdistance, turn=1.0, dt=1.0, thigmotaxis=0.0):
    """Factory for turn functions that adjust to boundaries.

    If the current distance to nearest border is within *maxdistance*,
    then the distribution of the angular deviations is more uniform, such
    that the subject is more likely to turn away from the boundary.
    The flattening is dependent on the deviation between the heading direction
    and the direction of the border. If a subject is heading straight towards
    the boundary, then the flattening is strongest.
    To simulate "wall hugging", the *thigmotaxis* argument can be set to a
    non-zero value. In this case, the change in subject heading is biased
    towards a direction parallel to the boundary.
    If the subjects is at a larger distance from the boundary than
    *maxdistance*, then the change in subjectheading is drawn from a Von Mises
    distribution with mu=0 and kappa inversely related to the square of *turn*.

    Parameters
    ----------
    maxdistance : float
    turn : float
        Roughly the number of turns per second, which determines how strongly
        the heading direction may change from step to step. Internally, it
        will be adjusted for the time step *dt*. At every time step, the
        heading direction will be changed by a random angle drawn from a
        Von Mises distribution with spread parameter kappa related to the
        inverse of turn**2.
    dt : float
        Time between steps
    thigmotaxis : float
        Strength of wall-hugging.

    Returns
    -------
    function
        A function that returns an angular deviation, given the current
        distance and angle towards nearest boundary.

    """
    kappa0 = 1 / ((turn * 2 * np.pi * dt) ** 2)

    def fcn(d, a):
        d = d / maxdistance

        if d > 1.0:
            return np.random.vonmises(0, kappa0, size=1)
        else:
            mu = (
                thigmotaxis
                * circ.diff(0.5 * np.pi, np.abs(a), directed=True)
                * (1 - d)
                * np.sign(a)
            )

            kappa = 1 - (1 - d) * circ.diff(0.5 * np.pi, np.abs(a)) / (0.5 * np.pi)

        return np.random.vonmises(mu, kappa0 * kappa, size=1)

    return fcn
