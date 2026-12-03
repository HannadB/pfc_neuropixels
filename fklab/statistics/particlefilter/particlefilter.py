"""
=======================================================================
Particle Filter (:mod:`fklab.statistics.particlefilter.particlefilter`)
=======================================================================

.. currentmodule:: fklab.statistics.particlefilter.particlefilter

Classes and functions for particle filtering.

"""
import filterpy.monte_carlo
import numpy as np

from fklab.version._internal_version._version import __version__

__all__ = ["ParticleFilter"]


# ParticleFilter expects a model object with the following methods:
#
# initialize(n)                       -> return n random particles
# predict(particles)                  -> return particles with predicted
#                                        future state
# update(particles, measurements)     -> return p(measurement|particles)
# ptransition(particlesX, particlesY) -> return transition probability
#                                        between all combinations of
#                                        particles in particlesX and
#                                        particlesY


class ParticleFilter:
    """Particle filter and smoother.

    Parameters
    ----------
    model :
        Model object that implements the required methods for
        initialization of particles, predicting the next state
        of particles, updating particles based on measurements
        and computing the state transition probability.
    nparticles : int
        Default number of particles. Can be overriden in `filter`
        and `smooth` methods.
    resample_threshold : float
        Threshold (fraction of number of particles) for determining
        if resampling of particles is needed. Value should be in range
        [0,1].
    resample_method : str
        Method for resampling. Valid values are: 'systematic',
        'stratified', 'residual', and 'multinomial'.

    """

    def __init__(
        self, m, nparticles=1000, resample_threshold=0.5, resample_method="systematic"
    ):
        self._model = m
        self._nparticles = int(nparticles)
        self._resample_threshold = float(resample_threshold)

        if not resample_method in ("systematic", "stratified", "residual", "multinomial"):
            raise ValueError(
                "Invalid resample method. Expecting one of: 'systematic', 'stratified', 'residual', 'multinomial'"
            )

        self._resample_method = resample_method

    def _resample(self, weights, method):

        if method == "systematic":
            return filterpy.monte_carlo.systematic_resample(weights)
        if method == "stratified":
            return filterpy.monte_carlo.stratified_resample(weights)
        if method == "residual":
            return filterpy.monte_carlo.residual_resample(weights)
        else:
            return filterpy.monte_carlo.multinomial_resample(weights)

    def options(self, **kwargs):
        opt = {
            "nparticles": self._nparticles,
            "resample_threshold": self._resample_threshold,
            "resample_method": self._resample_method,
        }

        opt.update(kwargs)

        return opt

    def filter(self, measurements, **kwargs):
        """Perform particle filtering given measurements

        Parameters
        ----------
        measurements : iterable
            List of measurements for each time step.
        **kwargs :
            Particle filter options (`nparticles`, `resample_threshold`
            `resample_method`).

        Returns
        -------
        particles, weights : list
            Lists with for each time step an array of particles and the
            associated array of weights.

        """

        options = self.options(**kwargs)

        n = len(measurements)

        # initialize particles
        particles, weights = self._model.initialize(options["nparticles"])

        filtered_particles = []
        filtered_weights = []

        for t in range(n):

            # predict next state
            particles = self._model.predict(particles)

            # update weights based on measurements
            weights = weights * self._model.update(particles, measurements[t])
            weights = weights / np.sum(weights)

            filtered_particles.append(particles)
            filtered_weights.append(weights)

            neff = 1 / np.sum(weights ** 2)

            if neff < (options["nparticles"] * options["resample_threshold"]):

                # resample
                particles = particles[self._resample(weights, options["resample_method"])]
                weights = np.ones(options["nparticles"]) / options["nparticles"]

        return filtered_particles, filtered_weights

    def smooth(self, measurements, **kwargs):
        """Perform particle smoothing given measurements

        Implements a reweighting particle smoother.
        See: https://cs.ubc.ca/~nando/papers/fasttwo.pdf
        and https://users.aalto.fi/~ssarka/course_k2012/handout7.pdf.

        Parameters
        ----------
        measurements : iterable
            List of measurements for each time step.
        **kwargs :
            Particle filter options (`nparticles`, `resample_threshold`
            `resample_method`).

        Returns
        -------
        particles, weights : list
            Lists with for each time step an array of particles and the
            associated array of weights.

        """
        n = len(measurements)

        particles, weights = self.filter(measurements, **kwargs)

        # implement reweighting particle smoother
        # see: https://cs.ubc.ca/~nando/papers/fasttwo.pdf
        # see: https://users.aalto.fi/~ssarka/course_k2012/handout7.pdf

        for t in reversed(range(n - 1)):

            # transition probabilities between all particle combinations
            ptransition = self._model.ptransition(particles[t], particles[t + 1])

            # compute new weights
            h = weights[t] * np.sum(
                weights[t + 1][None, :]
                * ptransition
                / (
                    np.sum(weights[t][:, None] * ptransition, axis=0, keepdims=True)
                    + 1e-10
                ),
                axis=1,
            )

            weights[t] = h / np.sum(h)

        return particles, weights
