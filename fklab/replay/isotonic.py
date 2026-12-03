"""
==================================================
Isotonic regression (:mod:`fklab.replay.isotonic`)
==================================================

.. currentmodule:: fklab.replay.isotonic

L1-norm isotonic regression.


"""

__all__ = ["IsotonicL1Regression"]

import heapq

import numpy as np
import scipy.interpolate
from sklearn.base import BaseEstimator


# Taken from: https://stats.stackexchange.com/a/459602/94255
def isotonic_regression_l1_total_order(y, w):
    """Finds a non-decreasing fit for the specified `y` under L1 norm.

    The O(n log n) algorithm is described in:
    "Isotonic Regression by Dynamic Programming", Gunter Rote, SOSA@SODA 2019.

    Parameters
    ----------
    y : the values to be fitted, 1d-numpy array.
    w : The loss weights vector, 1d-numpy array.

    Returns
    -------
    An isotonic fit for the specified `y` which minimizies the weighted
    L1 norm of the fit's residual.

    """
    
    h = []  # max heap of values
    p = np.zeros_like(y)  # breaking position
    for i in range(y.size):
        a_i = y[i]
        w_i = w[i]
        heapq.heappush(h, (-a_i, 2 * w_i))
        s = -w_i
        b_position, b_value = h[0]
        while s + b_value <= 0:
            s += b_value
            heapq.heappop(h)
            b_position, b_value = h[0]
        b_value += s
        h[0] = (b_position, b_value)
        p[i] = -b_position
    z = np.flip(np.minimum.accumulate(np.flip(p)))  # right_to_left_cumulative_min
    return z

class IsotonicL1Regression(BaseEstimator):
    def __init__(self, increasing=True):
        self.increasing=increasing
    
    def fit(self, X, y, sample_weight=None):
        
        if sample_weight is None:
            sample_weight = np.ones_like(y)
        
        if self.increasing:
            yhat = isotonic_regression_l1_total_order(y, sample_weight)
        else:
            yhat = -isotonic_regression_l1_total_order(-y, sample_weight)
        
        self.X_, self.y_ = X, yhat
        
        self.f_ = scipy.interpolate.interp1d(X, yhat, kind='linear',
                                             bounds_error="clip")
        
        return self
    
    def fit_transform(self, X, y=None, **fit_params):
        if y is None:
            # fit method of arity 1 (unsupervised transformation)
            return self.fit(X, **fit_params).transform(X)
        else:
            # fit method of arity 2 (supervised transformation)
            return self.fit(X, y, **fit_params).transform(X)
        
    def transform(self, T):
        return self.f_(T)
    
    def predict(self, X):
        return self.transform(X)
    
    def score(self, X, y, sample_weight=None):
        from sklearn.metrics import r2_score
        y_pred = self.predict(X)
        return r2_score(y, y_pred, sample_weight=sample_weight)
