"""
===========================================================================
Replay trajectory fitting and statistics (:mod:`fklab.replay.trajectories`)
===========================================================================

.. currentmodule:: fklab.replay.trajectories

Collection of tools to analyze neural replay trajectories.


"""

__all__ = [
    'trajectory_fit', 'isotonic_regressor', 'radon_line_fitter'
]

import functools
from collections import namedtuple

import numpy as np
import scipy
import scipy.interpolate
from sklearn.isotonic import IsotonicRegression

from fklab.statistics.core import monte_carlo_pvalue
import fklab.radon
from .shuffle import *
from .isotonic import IsotonicL1Regression

# define named tuples for line fitting results
RadonLineFitResult = namedtuple(
    "RadonLineFitResult",
    ["score", "slope", "intercept", "projection", "theta", "rho", "theta_vector", "rho_vector", "radon"],
    defaults = (None,None,None)
    )
IsotonicRegressionResult = namedtuple(
    "IsotonicRegressionResult", 
    ["rsquared", "score", "yhat", "increasing", "mean_posterior_mode"]
    )


def trajectory_fit(posteriors, fcn=None, population=None, time=1., pos=1.,
                   nshuffles=1000, test=True, test_interval=50, test_pvalue=0.01,
                   tails='right'):
    """Fit trajectory to posteriors and perform randomizations

    Parameters
    ----------
    posteriors : 2d array or list of 2d arrays
        the array is expected to represent a set of posterior probability distributions
        with time along the first dimension and space along the second dimension.
    fcn: callable
        function to apply to each decoded candidate event, and which should return
        two values: a scalar statistic (e.g. line fit score) and user-defined extra data.
    population : list of 2d arrays, optional
        provides the population of posteriors for pseudo event shuffles
        (if different from the posteriors to be tested)
    time: float scalar or list of 1d arrays
        Temporal bin sizes
    pos : float scalar or 1d array
        Spatial bin sizes
    nshuffles : int or dict
        the number of randomizations to perform. If dict, then the number of randomizations
        for each type of shuffle: space_cycle, time_shuffle and pseudo.
    test : bool
    test_interval : int
    test_pvalue : float
    tails :'right', 'left', 'both'

    Returns
    -------
    (scores, extra) : 
    summary : 
    shuffles :

    """

    # check posteriors
    if not isinstance(posteriors, (list, tuple)):
        posteriors = [posteriors,]
    
    if not all([ isinstance(x, np.ndarray) and x.ndim==2 for x in posteriors]):
        raise ValueError("Expecting 2d arrays")
    
    ntime = [x.shape[0] for x in posteriors]
    npos = posteriors[0].shape[1]

    if not all([x.shape[1]==npos for x in posteriors]):
        raise ValueError("Expecting that all posteriors have same number of position bins")

    # check population
    if population is None:
        population = posteriors
    elif not isinstance(posteriors, (list, tuple)):
        population = [population,]
    
    if not all([ isinstance(x, np.ndarray) and x.ndim==2 for x in population]):
        raise ValueError("Expecting 2d arrays for population")

    if not all([x.shape[1]==npos for x in population]):
        raise ValueError("Expecting that all population posteriors have same number of position bins")

    # check number of shuffle
    N = dict(space_cycle=0, space_shuffle=0, time_shuffle=0, pseudo=0)

    if isinstance(nshuffles, dict):
        N.update({k:int(v) for k,v in nshuffles.items() if k in N})
    else:
        nshuffles = int(nshuffles)
        N = {k:nshuffles for k in N.keys()}

    # check time
    if isinstance(time, (int,float)):
        time = float(time)
        time = [[np.arange(x)*time,] for x in ntime]
    elif not isinstance(time, (tuple,list)):
        raise ValueError("Invalid time vectors.")
    elif len(time)!=len(posteriors) or not all([na==len(nb) for na,nb in zip(ntime,time)]):
        raise ValueError("Invalid time vectors.")

    time = [[x,] for x in time]

    # dt = float(dt)
    # time = [[np.arange(x)*dt,] for x in ntime]

    # check pos
    if isinstance(pos, (int,float)):
        pos = float(pos)
        pos = np.arange(npos)*pos
    elif npos!=len(pos):
        raise ValueError("pos argument expected to be scalar or length {npos} vector.")
    
    if fcn is None:
        fcn = radon_line_fitter()

    # if not integrate is None and integrate>0:
    #     def fcn_integrate(p, *args, **kwargs):
    #         p = fklab.radon.local_integrate(p, n=integrate, axis=1)
    #         return fcn(p, *args, **kwargs)
    # else:
    #     fcn_integrate = fcn

    # perform computation on posteriors
    scores, extra = zip(*[fcn(posterior, time=t[0], pos=pos) for posterior, t in zip(posteriors, time)])

    shuffles = {k:None for k in N.keys()}

    # spatial cycle shuffle
    # call function that performs local integration,    
    if N['space_cycle']>0:
        shuffles['space_cycle'] = posterior_shuffle(
            posteriors, rand_spatial, lambda p,t: fcn(p, time=t, pos=pos),
            real_statistics=scores, N=N['space_cycle'],
            test=test, test_interval=test_interval, test_pvalue=test_pvalue,
            return_more=False, tails=tails, args=time)

    if N['space_shuffle']>0:
        shuffles['space_shuffle'] = posterior_shuffle(
            posteriors, functools.partial(rand_spatial, method='shuffle'), 
            lambda p,t: fcn(p, time=t, pos=pos),
            real_statistics=scores, N=N['space_shuffle'],
            test=test, test_interval=test_interval, test_pvalue=test_pvalue,
            return_more=False, tails=tails, args=time)

    # # pre-integrate posteriors to save computation
    # if not integrate is None and integrate>0:
    #     posteriors = [fklab.radon.local_integrate(posterior, n=integrate, axis=1) for posterior in posteriors]
    #     population = [fklab.radon.local_integrate(posterior, n=integrate, axis=1) for posterior in population]

    # temporal shuffle
    if N['time_shuffle']>0:
        shuffles['time_shuffle'] = posterior_shuffle(
            posteriors, rand_temporal, lambda p,t: fcn(p, time=t, pos=pos),
            real_statistics=scores, N=N['time_shuffle'],
            test=test, test_interval=test_interval, test_pvalue=test_pvalue,
            return_more=False, tails=tails, args=time)

    # pseudo shuffle
    nbins = np.unique([len(x) for x in posteriors])
    if N['pseudo']>0:
        shuffles['pseudo'] = posterior_pseudo_shuffle(
            population, lambda p,t: fcn(p, time=t, pos=pos), N=N['pseudo'],
            nbins=nbins, return_more=False,
            args={k:[np.arange(k)*dt,] for k in nbins})

    # compute monte carlo p-value and summarize shuffle distributions
    summary = {}
    for k,v in shuffles.items():
        if N[k]==0:
            continue
        if k=='pseudo':
            summary[k] = [ {'p': monte_carlo_pvalue(np.array(v[nt]), score, tails=tails),
                            'n': len(v[nt]),
                            'dist': np.percentile(v[nt], [1,2.5,5,10,25,50,75,90,95,97.5,99], axis=0)}
                            for score, nt in zip(scores, ntime)]
        else:
            summary[k] = [ {'p': monte_carlo_pvalue(np.array(x), score, tails=tails),
                            'n': len(x),
                            'dist': np.percentile(x, [0,1,2.5,5,10,25,50,75,90,95,97.5,99,100], axis=0)}
                            for score, x in zip(scores, v)]

    return (scores,extra), summary, shuffles


class isotonic_regressor:
    """Analyze replay trajectories with isotonic regression.

    Parameters
    ----------
    weighted : bool
        Compute probability-weighted isotonic regression.
    loss : 'L1' or 'L2'
        Whether to use L1 or L2 norm for isotonic regression.
        L1 norm is less sensitive to outliers.
    statistic : 'posterior', 'rsquared' or 'weighted rsquared'
        The statistic to compute. `posterior`: the (interpolated)
        posterior probability under the fitted trajectory. `rsquared`:
        the coefficient of determination of the prediction.
        `weighted rsquared`: coefficient of determinatation multiplied
        by the time-averaged posterior mode.
    integrate : None or int
        Local spatial integration window. Set to None for no integration.
    

    """

    def __init__(self, weighted=False, loss="L2", statistic="posterior", integrate=None):
        self.weighted_ = bool(weighted)
        self.loss_ = loss
        self.statistic_ = statistic
        self.integrate_= integrate if integrate is None else int(integrate)

        if not loss in ("L1", "L2"):
            raise ValueError("Valid values for loss argument are 'L1' and 'L2'")
        
        if not statistic in ("posterior", "rsquared", "weighted rsquared"):
            raise ValueError("Valid values for statistic argument are 'posterior', 'rsquared' and 'weighted_rsquared'")
        
        if not integrate is None and integrate<0:
            raise ValueError("Integrate argument must be >= 0.")

    def __call__(self, posterior, time=1., pos=1.):
        """Performs isotonic regression.

        Parameters
        ----------
        posterior : 2d array
            Posterior probability distributions. First dimension is time, second
            dimension is space.
        time : scalar or 1d array
            Time bin size (if scalar) or vector of time values.
        pos : scalar or 1d array
            Position bin size (if scalar) or vector of positions.

        Returns
        -------
        statistic : float
        IsotonicRegressionResult

        """
        if not self.integrate_ is None and self.integrate_>0:
            posterior = fklab.radon.local_integrate(posterior, n=self.integrate_, axis=1)

        sx, sy = posterior.shape
        
        if isinstance(time, (int,float)):
            time = np.arange(sx)*time
        elif len(time)!=sx:
            raise ValueError("time argument expected to be a vector with length {sx}.")
        
        if isinstance(pos, (int,float)):
            pos = np.arange(sy)*pos
        elif len(pos)!=sy:
            raise ValueError("pos argument expected to be a vector with length {sy}.")
        
        x = time
        y = pos[np.argmax(posterior, axis=1)]

        if self.loss_=="L2":
            regressor = IsotonicRegression
        elif self.loss_=="L1":
            regressor = IsotonicL1Regression
        else:
            raise ValueError("Invalid value for loss argument.")

        ir_inc = regressor(increasing=True)
        ir_dec = regressor(increasing=False)
        
        pmax = np.max(posterior, axis=1)
        pmax_mean = np.mean(pmax)
        
        if self.weighted_:
            w = pmax
        else:
            w = None
        
        yhat_inc = ir_inc.fit_transform(x, y, sample_weight=w)
        score_inc = ir_inc.score(x, y, sample_weight=w)
        
        yhat_dec = ir_dec.fit_transform(x, y, sample_weight=w)
        score_dec = ir_dec.score(x, y, sample_weight=w)
        
        # linearly interpolate posterior probability at yhat for each time bin
        pscore_inc = np.mean([
            scipy.interpolate.interp1d(pos,posterior[a,:], bounds_error=False, fill_value='extrapolate')(b) 
            for a,b in enumerate(yhat_inc)
            ])

        pscore_dec = np.mean([
            scipy.interpolate.interp1d(pos,posterior[a,:], bounds_error=False, fill_value='extrapolate')(b)
            for a,b in enumerate(yhat_dec)
            ])
        
        if self.statistic_=='posterior':
            stat_inc, stat_dec = pscore_inc, pscore_dec
        elif self.statistic_=='rsquared':
            stat_inc, stat_dec = score_inc, score_dec
        else: #statistic=='weighted rsquared'
            stat_inc, stat_dec = score_inc*pmax_mean, score_dec*pmax_mean
        
        if stat_inc>stat_dec:
            stat, pscore, score, yhat, increasing = stat_inc, pscore_inc, score_inc, yhat_inc, True
        else:
            stat, pscore, score, yhat, increasing = stat_dec, pscore_dec, score_dec, yhat_dec, False
        
        extra = IsotonicRegressionResult(score, pscore, yhat, increasing, pmax_mean)

        return stat, extra
    
    def slice(self, posterior, result, pos=1.):
        """Computes posterior probability under the fitted trajectory.

        Parameters
        ----------
        posterior : 2d array
            Posterior probability distributions. First dimension is time, second
            dimension is space.
        result : IsotonicRegressionResult
            The result of prior isotonic regression.
        pos : scalar or 1d array
            Position bin size (if scalar) or vector of positions.
        
        Returns
        -------
        1d array

        """
        if not self.integrate_ is None and self.integrate_>0:
            posterior = fklab.radon.local_integrate(posterior, n=self.integrate_, axis=1)

        sx, sy = posterior.shape

        if isinstance(pos, (int,float)):
            pos = np.arange(sy)*pos
        elif len(pos)!=sy:
            raise ValueError("pos argument expected to be a vector with length {sy}.")

        s = np.stack([scipy.interpolate.interp1d(
             pos, posterior[a,:], bounds_error=False, fill_value='extrapolate')(b) 
             for a,b in enumerate(result.yhat)
            ])
        
        return s
    
    def order_score(self, inbound, outbound, result, pos=1., nshuffle=0, **kwargs):
        """Computes replay order score and shuffle statistics.

        Parameters
        ----------
        inbound, outbound : 2d array
            Posterior probability distributions. First dimension is time, second
            dimension is space.
        result : IsotonicRegressionResult
            The result of prior isotonic regression.
        pos : scalar or 1d array
            Position bin size (if scalar) or vector of positions.
        nshuffle : int
            Number of shuffles to perform. Shuffles are performed by randomly
            swapping inbound and outbound posteriors independently for each
            time bin.
        
        Returns
        -------
        order_score : float
            Value between -1 and 1 that indicates how strongly the fitted trajectory
            is decoded as directional (the magnitude of the score) and if it agrees
            with the direction of the trajectory (sign of the score, negative values
            indicate reverse replay).
        shuffle_scores : 1d array
            Order scores after shuffling the data.
        pval : float
            Monte-Carlo p-value.

        """

        slice_in = self.slice(inbound, result, pos)
        slice_out = self.slice(outbound, result, pos)
        
        n = len(slice_in)

        order_score = (1 if result.increasing else -1) * np.sum(slice_out-slice_in) / np.sum(slice_out+slice_in)

        shuffle_scores = []
        pval = None
        if not nshuffle is None and nshuffle>0:
            for k in range(nshuffle):
                random_sign = np.random.choice([-1,1], n)
                shuffle_scores.append(
                    (1 if result.increasing else -1) * np.sum((slice_out-slice_in)*random_sign) / np.sum(slice_out+slice_in)
                )
                
            pval = fklab.statistics.core.monte_carlo_pvalue(shuffle_scores, order_score, tails="left")

        
        return order_score, shuffle_scores, pval
        

class radon_line_fitter:
    """Radon-based line fitter.

    Parameters
    ----------
    interpolation : string
        Interpolation method for `fklab.radon.RadonTransform`.
    oversampling : int
        Oversampling value for `fklab.radon.RadonTransform`.
    return_radon : bool
        Return full result of radon trasnform.
    integrate : None or int
        Local spatial integration window. Set to None for no integration.

    """
    def __init__(self, interpolation="Linear", oversampling=4, return_radon=False, integrate=None):
        self.interpolation_ = interpolation
        self.oversampling_ = int(oversampling)
        self.return_radon_ = bool(return_radon)
        self.integrate_= integrate if integrate is None else int(integrate)

        if not interpolation in ("Nearest", "Linear"):
            raise ValueError("Valid values for interpolation argument are 'Linear' and 'Nearest'.")
        
        if oversampling<=0:
            raise ValueError("Oversampling argument should be >= 1.")
        
        if not integrate is None and integrate<0:
            raise ValueError("Integrate argument must be >= 0.")

        self.tform_ = fklab.radon.RadonTransform(
            interpolation=self.interpolation_,
            constraint='X',
            oversampling=self.oversampling_,
            pad='Median')
    
    def __call__(self, posterior, time=1., pos=1.):
        """Performs line fitting.

        Parameters
        ----------
        posterior : 2d array
            Posterior probability distributions. First dimension is time, second
            dimension is space.
        time : scalar or 1d array
            Time bin size (if scalar) or vector of time values.
        pos : scalar or 1d array
            Position bin size (if scalar) or vector of positions.

        Returns
        -------
        statistic : float
        RadonLineFitResult
        
        """

        if not self.integrate_ is None and self.integrate_>0:
            posterior = fklab.radon.local_integrate(posterior, n=self.integrate_, axis=1)

        # only construct x and y when dt and dx are scalars
        if not isinstance(time, np.ndarray) or len(time)==1:
            time = np.arange(posterior.shape[0])*float(time)
        
        if not isinstance(pos, np.ndarray) or len(pos)==1:
            pos = np.arange(posterior.shape[1])*float(pos)

        (slope, intercept), score, (rform, theta, rho, thetamax, rhomax), proj = \
            self.tform_.fit_line(posterior, time, pos)
        
        if self.return_radon_:
            extra = RadonLineFitResult(
                score, slope, intercept, proj, thetamax, rhomax,
                theta, rho, rform
            )
        else:
            extra = RadonLineFitResult(score, slope, intercept, proj, thetamax, rhomax)

        return score, extra
    
    def slice(self, posterior, result):
        """Computes posterior probability under the fitted trajectory.

        Parameters
        ----------
        posterior : 2d array
            Posterior probability distributions. First dimension is time, second
            dimension is space.
        result : RadonLineFitResult
            The result of prior radon-based line fit.
        
        Returns
        -------
        1d array

        """

        if not self.integrate_ is None and self.integrate_>0:
            posterior = fklab.radon.local_integrate(posterior, n=self.integrate_, axis=1)
        
        s = self.tform_.padded_slice(posterior, result.theta, result.rho)

        return s
    
    def order_score(self, inbound, outbound, result, nshuffle=0, **kwargs):
        """Computes replay order score and shuffle statistics.

        Parameters
        ----------
        inbound, outbound : 2d array
            Posterior probability distributions. First dimension is time, second
            dimension is space.
        result : RadonLineFitResult
            The result of prior radon-based line fit
        nshuffle : int
            Number of shuffles to perform. Shuffles are performed by randomly
            swapping inbound and outbound posteriors independently for each
            time bin.
        
        Returns
        -------
        order_score : float
            Value between -1 and 1 that indicates how strongly the fitted trajectory
            is decoded as directional (the magnitude of the score) and if it agrees
            with the direction of the trajectory (sign of the score, negative values
            indicate reverse replay).
        shuffle_scores : 1d array
            Order scores after shuffling the data.
        pval : float
            Monte-Carlo p-value.

        """

        slice_in = self.slice(inbound, result)
        slice_out = self.slice(outbound, result)
        
        n = len(slice_in)

        order_score = np.sign(result.slope) * np.sum(slice_out-slice_in) / np.sum(slice_out+slice_in)

        shuffle_scores = []
        pval = None
        if not nshuffle is None and nshuffle>0:
            for k in range(nshuffle):
                random_sign = np.random.choice([-1,1], n)
                shuffle_scores.append(
                    np.sign(result.slope) * np.sum((slice_out-slice_in)*random_sign) / np.sum(slice_out+slice_in)
                )
                
            pval = fklab.statistics.core.monte_carlo_pvalue(shuffle_scores, order_score, tails="left")

        
        return order_score, shuffle_scores, pval



