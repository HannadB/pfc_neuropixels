"""
===========================================================================
Particle Filter (:mod:`fklab.statistics.particlefilter.discretegraphmodel`)
===========================================================================

.. currentmodule:: fklab.statistics.particlefilter.discretegraphmodel

Classes and functions for particle filtering on graphs.

"""
import random

import networkx
import numpy as np
import scipy.stats

from fklab.version._internal_version._version import __version__

__all__ = [
    "graph_to_nx",
    "discrete_kernel_density",
    "discrete_graph_state_space",
    "discrete_graph_model",
    "swapfcn",
    "poisson_stepfcn",
    "halfnormal_stepfcn",
    "halfstudentt_stepfcn",
]


# construct networkx graph with nodes being the discrete
# positions for particles

# the main reason to create this connected graph is to be able to
# find neighboring points


def nx_add_polyline(g, p, labels, dx=1):
    """Add polyline to existing networkx graph.

    Helper function for `graph_to_nx`.

    Parameters
    ----------
    g : networkx.Graph
    p : fklab.geometry.shapes.polyline
    labels : (str,str)
        Labels of the polyline start and end points
    dx : float
        Desired inter-node distance

    Returns
    -------
    Distance along polyline of added nodes

    """

    # regularly spaced points on edge
    # note that first and last point coincide with nodes in graph_shape
    x = np.linspace(0, p.pathlength, 1 + int(np.ceil(p.pathlength / dx)))

    # actual dx
    dx = np.mean(np.diff(x))

    # subtract small value from end point
    # (because in linearized space, an edge is defined as a half open interval)
    x[-1] = x[-1] - 0.00001

    # exclude start/end node if already exist in graph
    sl = slice(int(labels[0] in g.nodes), len(x) - int(labels[1] in g.nodes))

    # create node labels
    n = [
        labels[0],
        *["{}_{}".format(p.name, k + 1) for k in range(len(x) - 2)],
        labels[1],
    ]

    # add path to networkx graph
    networkx.add_path(g, n, weight=dx)

    return x[sl]


def graph_to_nx(graph, nodes, dx=1):
    """Construct networkx graph from graph shape.

    Parameters
    ----------
    graph : fklab.geometry.shapes.graph
    nodes : (str,...)
        Labels of graph nodes.
    dx : float

    Returns
    -------
    g : networkx.Graph
    Px : 1d array
        Linearized distance of the created nodes along graph

    """

    g = networkx.Graph()

    Px = []
    Pe = []

    for k, (p, e) in enumerate(zip(graph._polylines, graph._edges)):

        Px.append(nx_add_polyline(g, p, [nodes[e[0]], nodes[e[1]]], dx=dx))
        Pe.append(np.zeros(len(Px[-1]), dtype=np.int) + k)

    Px = graph.edge2path((np.concatenate(Pe), np.concatenate(Px)))

    return g, Px


def discrete_kernel_density(
    distances, x=None, weights=None, kernel="normal", bandwidth=1
):
    """Kernel density estimation on graph.

    Parameters
    ----------
    distances : 2d array
        Matrix of distances between all pairs of points on graph.
    x : 1d array
        Indices into first dimension of distance matrix
    weights : 1d array
        Weights corresponding to each value in `x`. By default, all
        points are weighed equally.
    kernel : str or callable
        Callable that converts a distance into probability. If "normal",
        uses a normal distribution with bandwidth set to `bandwidth`.
    bandwidth : float
        Bandwidth of normal kernel.

    Returns
    -------
    1d array

    """

    # the distances matrix should have the pairwise distances of all
    # possible discrete points in the space
    # x should be indices into distances matrix

    # at every x, a kernel with given bandwidth and weight is placed
    # all kernels are summed

    if x is None:
        x = np.arange(len(distances), dtype=int)

    if weights is None:
        weights = np.ones_like(x, dtype=float)

    if kernel is None or kernel == "normal":
        kernel = scipy.stats.norm(0, bandwidth).pdf

    # convert distance to probability
    w = kernel(distances)
    # let's apply correction for end and branch points
    # such that with a uniform distribution of samples
    # `x` we obtain a uniform density
    w = w / np.sum(w, axis=0, keepdims=True)

    return np.average(w[x, :], axis=0, weights=weights)


# This class represents a discrete state space on a graph.
# Each state has two values: the current node on the graph
# and the most recently visited neighboring node (which can
# be -1 if unknown)
class discrete_graph_state_space:
    """Discrete state space on a graph.

    Helper class for `discrete_graph_model` class.

    Parameters
    ----------
    graph : networkx.Graph
        As constructed with `graph_to_nx`.

    Attributes
    ----------
    numnodes
    nodes
    states

    """

    def __init__(self, graph):
        self._graph = graph

        # map from node label to node index
        self._node_index = {key: k for k, key in enumerate(graph.nodes)}

        # find neighbors
        # map from node index to set of neighboring node indices
        self._neighbors_idx = {
            k: set([self._node_index[key] for key in graph.neighbors(node)])
            for k, node in enumerate(graph.nodes)
        }
        # list of number of neighbors for each node
        self._num_neighbors = np.array(
            [len(list(graph.neighbors(node))) for node in graph.nodes]
        )

        # define all possible states
        # state hastwo elements: the current node and the most recently
        # visited neighboring node (which can be -1 if unknown)
        self._all_states = []

        for s, nbors in self._neighbors_idx.items():
            # add state with last visisted neighbor unknown
            self._all_states.append([s, -1])
            # add states for each neighbor being visited last
            for nbor in nbors:
                self._all_states.append([s, nbor])

        self._all_states = np.array(self._all_states, dtype=np.int)

        # map from state tuple to state index
        self._state_map = {tuple(s): k for k, s in enumerate(self._all_states)}

    @property
    def numnodes(self):
        """Number of nodes in graph"""
        return self._graph.number_of_nodes()

    def __len__(self):
        return self._graph.number_of_nodes()

    @property
    def nodes(self):
        """Node labels."""
        return list(self._graph.nodes)

    def node2index(self, n):
        """Look up index of node

        Parameters
        ----------
        n : str
            Node label.

        Returns
        -------
        int :
            Node index.

        """
        return self._node_index[n]

    def node2neighbors(self, n, index=False):
        """Look up direct neighbors of node.

        Parameters
        ----------
        n : str
            Node label.
        index : bool
            Return index or labels of neighborig nodes.

        Returns
        -------
        neighbors : list

        """
        b = self._neighbors_index[self._node_index[n]]
        if not index:
            b = [self._graph.nodes[k] for k in b]

        return b

    def index2neighbors(self, k):
        """Look up direct neighbors of node.

        Parameters
        ----------
        k : int
            Node index.

        Returns
        -------
        neighbors : list of indices

        """
        return self._neighbors_idx[k]

    def index2num_neighbors(self, k):
        """Look up number of direct neighbors of node.

        Parameters
        ----------
        k : int
            Node index.

        Returns
        -------
        int

        """
        return self._num_neighbors[k]

    @property
    def states(self):
        """All states in space.

        A state has two elements: the current node in the graph
        and the most recently visited direct neighboring node
        (which can -1 of unknown).
        """
        return self._all_states

    def state2index(self, s):
        """Look up index of state.

        Parameters
        ----------
        s : (int, int)
            State tuple with node indices.

        Returns
        -------
        int

        """
        return self._state_map[tuple(s)]

    def state2random_neighbor(self, s):
        """Pick randomly next available neighboring node.

        For a given state (x,y) with current node x and
        previously visited node y, this method will return
        any neighboring node of x that is not y.

        Parameters
        ----------
        s : int or (int, int)
            Either a state tuple, or state index.

        Returns
        -------
        int or None
            Index of neighboring node, or `None` if
            no neighbor is available.

        """

        if isinstance(s, int):
            s = self._all_states[s]

        available_neighbors = tuple(self._neighbors_idx[s[0]] - set([s[1]]))

        if len(available_neighbors) > 0:
            return random.choice(available_neighbors)
        else:
            return None


# This class models a correlated random walk on a graph.
# It takes three functions to change its behavior:
# swapfcn(particles) -> for each particle returns True/False if traversal direction should change
# stepfcn(particles) -> for each particle returns the number of nodes to travel
# likelihoodfcn(particles, measurement) -> for each particle returns the probability p(measurement|particle)
class discrete_graph_model:
    """Model for particle filtering on discrete graph.

    Parameters
    ----------
    graph : networkx.Graph
        As constructed with `graph_to_nx`.
    swapfcn : callable
    stepfcn : callable
    likelihoodfcn : callable

    Attributes
    ----------
    statespace

    """

    def __init__(self, graph, swapfcn, stepfcn, likelihoodfcn):

        self._state_space = discrete_graph_state_space(graph)
        self._swapfcn = swapfcn
        self._stepfcn = stepfcn
        self._likelihoodfcn = likelihoodfcn

        self._computed_transition_matrix = False
        self._transition_matrix = None

    @property
    def statespace(self):
        """State space object."""
        return self._state_space

    def generate(self, nsteps=100, ntrajectories=1):
        """Generate random trajectory on graph.

        Parameters
        ----------
        nsteps : int
            Number of steps in trajectory.
        ntrajectories : int
            Number of trajectories.

        Returns
        -------
        array
            Array of shape (ntrajectories, nsteps) with
            state indices that represent generated trajectories.

        """

        p = np.zeros((ntrajectories, nsteps), dtype=int)
        p[:, 0] = self.initialize(N=ntrajectories)[0]

        for step in range(nsteps - 1):
            p[:, step + 1] = self.predict(p[:, step])

        return p

    def initialize(self, N=1000):
        """Initialize particles.

        Parameters
        ----------
        N : int
            Number of particles

        Returns
        -------
        particles : 1d array
        weights : 1d array

        """

        # randomly draw initial particles from set of states
        # with most recently visited graph node = -1
        particles = np.random.choice(
            np.flatnonzero(self._state_space.states[:, 1] < 0), size=N
        )

        # give all particles equal weight
        weights = np.ones(N) / N

        return particles, weights

    def predict(self, particles):
        """Predict next particle state.

        Parameters
        ----------
        particles : 1d array
            Array of state indices.

        Returns
        -------
        particles

        """

        nparticles = len(particles)

        # convert indices to states
        states = self._state_space.states[particles]

        swap = self._swapfcn(states)
        step = self._stepfcn(states)

        for s in range(nparticles):

            if step[s] == 0:
                continue  # alternatively, set new_state[s,1] = -1

            x, x0 = states[s, :]

            if swap[s] and x0 >= 0:
                x, x0 = x0, x
                step[s] = step[s] - 1

            for k in range(step[s]):
                nn = self._state_space.state2random_neighbor((x, x0))
                if not nn is None:
                    x0 = x
                    x = nn
                else:
                    x0 = -1

            states[s, :] = [x, x0]

        new_particles = np.zeros_like(particles)
        for k, n in enumerate(states):
            new_particles[k] = self._state_space.state2index(n)

        return new_particles

    def update(self, particles, measurement):
        """Compute likelihood of measurement given particles.

        Parameters
        ----------
        particles : 1d array
            Array of state indices
        measurement :
            A suitable measurement object that is accepted
            by the likelihood function.

        Returns
        -------
        likelihood : 1d array

        """

        L = self._likelihoodfcn(self._state_space.states[particles], measurement)
        return L

    def ptransition(self, p1, p2, **kwargs):
        """Compute transition probability.

        Parameters
        ----------
        p1, p2 : 1d array
            Particles represented as arrays of state indices.

        Returns
        -------
        array :
            2d array of transition probabilities for every pair
            of input particles.

        """
        tm = self.transition_matrix(**kwargs)

        return tm[p1[:, None], p2[None, :]]

    def transition_matrix(self, N=1000, force=False):
        """Compute transition matrix for all state pairs.

        Once computed, the matrix is stored internally for
        future use.

        Parameters
        ----------
        N : int
            Number of simulation to perform for computing the
            transition matrix.
        force : bool
            Force recompute of the transition matrix.

        Returns
        -------
        2d array

        """

        if self._computed_transition_matrix and not force:
            return self._transition_matrix

        transition_matrix = []

        state_idx = np.zeros(N, dtype=int)

        for s in range(len(self._state_space.states)):  # .states:

            p_idx = self.predict(state_idx)

            transition_matrix.append(
                np.bincount(p_idx, minlength=len(self._state_space.states)) / N
            )

            state_idx += 1

        transition_matrix = np.row_stack(transition_matrix)

        self._transition_matrix = transition_matrix
        self._computed_transition_matrix = True

        return transition_matrix

    def sample_transition_matrix(self, particles, n=1, **kwargs):
        """Sample from the transition matrix.

        Parameters
        ----------
        particles : 1d array
            Array of state indices.
        n : int
            Number of samples.
        **kwargs :
            Optional arguments that are passed to `transition_matrix`
            method.

        Returns
        -------
        array :
            2d particles array of shape (nparticles,) or
            (nsamples, nparticles) with state indices.

        """

        tm = self.transition_matrix(**kwargs)

        new_particles = np.zeros((n, len(particles)), dtype=int)

        for k, p in enumerate(particles):
            new_particles[:, k] = np.random.choice(len(tm), size=n, p=tm[p])

        # new_particles = np.transpose(r, (1,0,2))

        if n == 1:
            new_particles = np.squeeze(new_particles, axis=0)

        return new_particles


def swapfcn(p=0.05):
    """Random switching of direction in 1D.

    Parameters
    ----------
    p : float
        Probability of switching direction

    Returns
    -------
    callable

    """

    def _inner_fcn(states):
        return np.random.uniform(0, 1, len(states)) < p

    return _inner_fcn


def poisson_stepfcn(mu=3):
    """Poisson random number of steps.

    Parameters
    ----------
    mu : float
        Mean number of steps

    Returns
    -------
    callable

    """

    def _inner_fcn(states):
        return scipy.stats.poisson.rvs(mu, size=(len(states),)).astype(np.int)

    return _inner_fcn


def halfnormal_stepfcn(mu=3):
    """Half-normal random number of steps.

    Parameters
    ----------
    mu : float
        Mean number of steps

    Returns
    -------
    callable

    """

    scale = mu * np.sqrt(np.pi) / np.sqrt(2)

    def _inner_fcn(states):
        return np.round(
            scipy.stats.halfnorm.rvs(scale=scale, size=(len(states),))
        ).astype(int)

    return _inner_fcn


def halfstudentt_stepfcn(mu=3):
    """Half Student-T random number of steps.

    Parameters
    ----------
    mu : float
        Scale factor for Student-T distribution

    Returns
    -------
    callable

    """

    def _inner_fcn(states):
        return np.round(
            np.abs(scipy.stats.t.rvs(scale=mu, df=1, size=(len(states),)))
        ).astype(int)

    return _inner_fcn
