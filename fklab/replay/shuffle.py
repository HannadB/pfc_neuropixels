"""
====================================================================
Utilities for shuffle-based statistics (:mod:`fklab.replay.shuffle`)
====================================================================

.. currentmodule:: fklab.replay.shuffle

Utilities for shuffling posterior distributions and computing shuffle
statistics.

"""

__all__ = [
    'test_if_abort_shuffles', 'rand_spatial', 'rand_temporal',
    'rand_pseudo', 'posterior_shuffle', 'posterior_pseudo_shuffle'
]

import itertools
import collections

import numpy as np
import scipy.stats

import fklab.utilities.general


def test_if_abort_shuffles(value, shuffles, pvalue=0.01, alpha=None, tails='right'):
    """Test if we have sufficient shuffles

    Given a distribution of scores (n shuffles + real score), define p as the
    probability of drawing a score < real score, and define k as the number of
    shuffles with a score < real score. Our null hypothesis is that p>=alpha,
    where alpha is the smallest p-value for the number of shuffles (i.e. 1/(n+1)).
    We compute the probability of drawing k or fewer scores out of n shuffles
    that are smaller than the real score under a binomial distribution with a
    probability parameter of 1-alpha.

    For example, let's assume we have performed 100 shuffles and 50 of these
    shuffles have a score that is smaller than the real score, and the other
    50 shuffles have a score that is equal or larger than the real score. The
    smallest Monte-Carlo p-value that we could obtain with 100 shuffles is
    1/(100+1) = 0.0099. In other words, if the true p-value for our event is
    smaller than 0.0099, we expect to find shuffle scores that are smaller than
    the real score with a probability of (1-0.0099). Using a binomial distribution
    that models drawing shuffle scores < real score with a probability of (1-0.0099),
    we can now compute how likely it is to observe exactly 50 or fewer shuffle
    scores < real score, according to: binom.cdf(50, 100+1, (1-0.0099)).
    In this example, the resulting probability is extremely low and we would
    conclude that it is unlikely that this particular event has a true p-value
    (in the limit of infinite shuffles) that is smaller than 1/(100+1). In practice,
    we test if the resulting probability from the binomial is below a user-defined
    cut-off value (e.g. 0.01).

    In the same example, if we had observed 97 shuffles with a score < real score,
    then binomial cdf calculation would yield 0.018 and with a threshold of 0.01 we
    would decide to continue with extra shuffles.

    Parameters
    ----------
    value : scalar or nd-array like
        true score
    shuffles : nd-array like
        shuffle scores
    pvalue : scalar, optional
        decision p-value
    alpha : scalar, optional
        target p-value. By default will be the smallest Monte-Carlo p-value.
    tails : 'right', 'left', 'both'

    Returns
    -------
    bool
        whether we can abort the shuffling procedure

    """

    # shuffles: nd array -> shape is (n,) or (n,a,b,c,...)
    # value: scalar or nd array -> (1,) or (a,b,c,...)

    if tails == 'right':
        cmp_fcn = np.less
    elif tails == 'left':
        cmp_fcn = np.greater
    elif tails == 'both':
        cmp_fcn = lambda x, y: np.abs(x)<np.abs(y)
    else:
        raise ValueError("Invalid tails.")

    shuffles = np.atleast_1d(np.asanyarray(shuffles))
    value = np.atleast_1d(np.asanyarray(value))

    if (value.ndim==shuffles.ndim-1):
        value = value[None,:]

    if shuffles.ndim!=value.ndim or (shuffles.ndim>1 and shuffles.shape[1:]!=value.shape[1:]):
        raise ValueError('Incompatible shapes')

    p = 1.
    n = len(shuffles) + 1

    if n==1:
        return p<pvalue

    if alpha is None:
        alpha = 1./n

    k = np.sum(cmp_fcn(shuffles,value), axis=0)

    p = scipy.stats.binom.cdf(k, n, 1-alpha)

    return np.all(p<pvalue)


# 1. spatial randomization (cycle, shuffle)
#    per posterior along axis 1
def rand_spatial(posterior, method='roll'):
    """Randomize posteriors along second axis

    Parameters
    ----------
    posterior : nd-array
        Posteriors after decoding with time along the first axis and decoded
        variables along the second and higher axes. The first decoded variable
        (i.e. along the second axis) is odten spatial location in a maze.
        The randomization will be performed along the second (spatial) axis,
        coherently for all higher dimensions, and independently for the
        posteriors at each time point.
    method : 'roll' or 'shuffle'

    Returns
    -------
    randomized posterior

    """
    return fklab.utilities.general.randomize(posterior, axis=1, 
        method=method, group=np.arange(2,posterior.ndim).tolist())[0]

# 2. temporal randomization (shuffle)
#    per posterior along axis 0
def rand_temporal(posterior):
    """Randomize posteriors along first (time) axis

    Parameters
    ----------
    posterior : nd-array
        Posteriors after decoding with time along the first axis and decoded
        variables along the second and higher axes. The first decoded variable
        (i.e. along the second axis) is odten spatial location in a maze.
        The randomization will be performed along the first (time) axis,
        coherently for all decoded variable dimensions.

    Returns
    -------
    randomized posterior

    """
    return fklab.utilities.general.randomize(posterior, axis=0,
        method='shuffle', group=np.arange(1,posterior.ndim).tolist())[0]

# 3. pseudo event randomization
#    for each unique # time bins
def rand_pseudo(posteriors, n):
    """Randomly draw n posteriors from population of posteriors

    Parameters
    ----------
    posteriors : nd-array
        Posteriors after decoding with time along the first axis and decoded
        variables along the second and higher axes. The first decoded variable
        (i.e. along the second axis) is odten spatial location in a maze.
        The function expects a population of posteriors, usually constructed
        by concatenating posteriors obtained from decoding in separate time
        windows (e.g. sharp-wave ripple bursts). 
    n : int
        The number of posteriors to draw from the population of posteriors.

    Returns
    -------
    randomized posterior

    """
    N = len(posteriors)
    return posteriors[np.random.choice(N, size=n, replace=False)]


# for randomizations 1. and 2.
# loop through posteriors
# create N randomizations
# for each randomization perform computation -> return statistic(s) + other results
# after M randomizations, test if continue based on shuffle statistic(s) and real statistic
def posterior_shuffle(posteriors, randomize, function, real_statistics=None,
                      N=1000, test=True, test_interval=50, test_pvalue=0.01,
                      return_more=False, tails='right', args=[], kwargs=[]):
    """Compute shuffle statistics on posterior probability distributions

    Parameters
    ----------
    posteriors : list of nd arrays
    randomize : callable
        Randomization function that take a 2d array as its only input.
        For example, `rand_spatial` or `rand_temporal`.
    function : callable
        Function that computes a statistic on on the posterior distributions.
        It should take a 2d array as its first argument and should return 
        the computed statistic(s) and optional extra information.
    real_statistics : list
        List of the real statistics (without shuffling) of all posteriors.
    N : int
        The number of shuffles to perform.
    test : bool
        Test at intervals if we have performed sufficient number of shuffles
        to rule out a significant difference with the real statistic.
        See `test_if_abort_shuffles`.
    test_interval : int
        The interval (in number of shuffles) to use for testing that sufficient
        number of shuffles have been performed.
    test_pvalue : float
        P-value argument for `test_if_abort_shuffles`.
    return_more : bool
        Also return the extra information returned by `function`.
    tails : string
        Tails argument for `test_if_abort_shuffles`.
    args, kwargs : iterables
        Extra arguments for `function`. Can either be separate arguments for each
        posterior or arguments for all posteriors (iterable of length 1).

    Returns
    -------
    statistics : list
        Shuffle statistics for each posterior
    more : list
        Extra information returned by `function`
    
    """
    all_shuffle_statistics = []
    all_shuffle_more = []

    if test and real_statistics is None:
        raise ValueError('Real statistics are needed for interval testing.')
    elif not test:
        real_statistics = []
    
    if len(args)>0 and len(args)!=len(posteriors):
        raise ValueError('Incorrect number of extra function args')
    
    if len(kwargs)>0 and len(kwargs)!=len(posteriors):
        raise ValueError('Incorrect number of extra function kwargs')
    
    for posterior, real_statistic, arg, kw in itertools.zip_longest(posteriors, real_statistics, args, kwargs):
        
        if arg is None: arg = []
        if kw is None: kw = {}
        
        shuffle_statistics = []
        shuffle_more = []

        for iteration in range(N):

            rnd = randomize(posterior)
            statistic, more = function(rnd, *arg, **kw)

            shuffle_statistics.append(statistic)

            if return_more:
                shuffle_more.append(more) # if requested

            if test and ((iteration+1)%test_interval)==0:
                if test_if_abort_shuffles(real_statistic, shuffle_statistics,
                                          pvalue=test_pvalue, alpha=None, tails=tails):
                    break

        all_shuffle_statistics.append(shuffle_statistics)
        
        if return_more:
            all_shuffle_more.append(shuffle_more)

    if return_more:
        return all_shuffle_statistics, all_shuffle_more
    else:
        return all_shuffle_statistics


# for randomization 3.
# find unique # time bins across all posteriors
# for each # time bins
# create N randomizations
# for each randomization perform computation -> return statistic(s) + other results
# (either we do not periodically test whether to continue, or do it with smallest real value)
def posterior_pseudo_shuffle(posteriors, function, nbins=None, N=1000, return_more=False,
                             args=None, kwargs=None):
    """Perform pseudo-event randomization.

    Parameters
    ----------
    posteriors : list of ndarrays
    function : callable
        Function that computes a statistic on on the posterior distributions.
        It should take a 2d array as its first argument and should return 
        the computed statistic(s) and optional extra information.
    nbins : int or list of int, optional
    N : int
        The number of shuffles to perform.
    return_more : bool
        Also return the extra information returned by `function`.
    args, kwargs : dict of list, dict of dict
        Extra arguments for `function` for each unique number of time bins.

    Returns
    -------
    statistics : dict
        Shuffle statistics for each unique number of time bins in posteriors.
    more : dict
        Extra information returned by `function` for each unique number of
        time bins in posteriors.

    """
    shuffle_statistics = collections.defaultdict(list)
    shuffle_more = collections.defaultdict(list)

    if nbins is None:
        nbins = [len(x) for x in posteriors]
    elif not isinstance(nbins, (list, tuple)):
        nbins= [nbins,]
    
    num_unique = np.unique(nbins)

    population = np.concatenate(posteriors, axis=0)

    for n in num_unique:
        
        if args is None: arg = []
        else: arg = args[n]
        
        if kwargs is None: kw = {}
        else: kw = kwargs[n]

        for iteration in range(N):

            rnd = rand_pseudo(population, n)
            statistic, more = function(rnd, *arg, **kw)

            shuffle_statistics[n].append(statistic)

            if return_more:
                shuffle_more[n].append(more) # if requested

    if return_more:
        return shuffle_statistics, shuffle_more
    else:
        return shuffle_statistics
