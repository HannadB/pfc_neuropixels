"""
.. currentmodule:: fklab.behavior.learning

Markov Chain Monte Carlo (MCMC)  fitting of behavioral learning curves.


"""
from fklab.version._internal_version._version import __version__

__all__ = [
    "randomwalk_learning_curve",
    "smoothed_learning_curve",
    "sigmoid_learning_curve",
    "plot_trial_bands",
    "visualize_learning_curves",
    "BinaryResponseSet",
]

from collections import Mapping
import collections.abc

import numpy as np
import scipy as sp

import matplotlib
import matplotlib.pyplot as plt

import pymc3 as pm
import theano.tensor as t

import fklab.plot.plots
from fklab.statistics.core import beta_reparameterize
from fklab.statistics.mcmc import summarize_trace
from fklab.utilities.general import dict_merge, map_dict


# define logit and inverse logit functions
def _tinvlogit(x):
    return t.exp(x) / (1 + t.exp(x))


def randomwalk_learning_curve(
    observations,
    baseline=0.0,
    target=1.0,
    learning_window=0.2,
    mcmc_options=None,
    summary_options=None,
):
    """Fit random walk learning curve.

    Parameters
    ----------
    observations : 1d array or BinaryResponseSet
        Vector of observed responses with success=1 and failure=0,
        or a BinaryResponseSet object.
    baseline : float
        The starting success probability. Used together with `target`
        and `learning_window` to compute step size prior.
    target : float
        The expected final success probability. Used together with
        `baseline` and `learning_window` to compute step size prior.
    learning_window : float or int
        The expected fraction or number of trials over which performance
        increases from baseline to target. Used together with `baseline`
        and `target` to compute step size prior.
    mcmc_options : {draws:1000, tune:1000, chains:2}
        parameters for MCMC sampling
    summary_options: {alpha:0.01, chance=None, examples:30}

    Returns
    -------
    result : dict
    trace
    """
    data = BinaryResponseSet.parse(observations)

    response = data["response"]
    Nobs = len(response)

    if learning_window < 1:
        # expressed as fraction of total number of trials
        # over which response probability goes from baseline to target
        learning_window = learning_window * Nobs

    mcmc = dict(draws=1000, tune=1000, chains=2)
    if isinstance(mcmc_options, Mapping):
        mcmc.update(mcmc_options)

    summary = dict(alpha=0.01, chance=None, examples=30)
    if isinstance(summary_options, Mapping):
        summary.update(summary_options)

    # convert step size to domain of latent variable
    d = np.maximum(0.001, np.minimum([baseline, target], 0.999))
    d = np.diff(np.log(d / (1 - d)))  # logit

    stepsize_prior = float(d / learning_window)

    result = {
        "data": dict(data),
        "options": {
            "priors": {
                "baseline": baseline,
                "learning_window": learning_window,
                "learning_rate": stepsize_prior,
            },
            "mcmc": mcmc,
            "summary": summary,
        },
        "fit": {},
    }

    with pm.Model() as sigmoid_model:

        stepsize = pm.Exponential("stepsize", lam=1.0 / stepsize_prior)

        pm.Deterministic(
            "learning_rate", _tinvlogit(0.5 * stepsize) - _tinvlogit(-0.5 * stepsize)
        )

        # init = np.log(baseline/(1.-baseline))
        # init = pm.Normal.dist(mu=init, sd=5)
        # init = pm.distributions.transforms.LogOdds().apply(
        #    pm.Beta.dist(*beta_reparameterize(baseline)))

        x = pm.distributions.timeseries.GaussianRandomWalk(
            "x",
            sd=1.0,
            # init=init,
            shape=Nobs,
        )

        p = pm.Deterministic("p", _tinvlogit(x * stepsize))

        n = pm.Bernoulli("n", p=p, observed=response)

        # sample
        trace = pm.sample(**mcmc)

    # summarize parameters

    result["fit"]["parameters"] = summarize_trace(
        trace,
        varnames=["learning_rate", "stepsize"],
        alpha=summary["alpha"],
        reference=None,
    )

    # summarize learning curve
    p = trace["p"]

    result["fit"]["posterior"] = {
        "median": np.median(p, axis=0),
        "mean": np.mean(p, axis=0),
        "cred90": np.percentile(p, [5, 95], axis=0).T,
        "cred95": np.percentile(p, [2.5, 97.5], axis=0).T,
        "cred99": np.percentile(p, [0.5, 99.5], axis=0).T,
        "trials": data["trials"],
    }

    result["learning_curve"] = {
        "center": result["fit"]["posterior"]["median"],
        "region90": result["fit"]["posterior"]["cred90"],
        "region95": result["fit"]["posterior"]["cred95"],
        "region99": result["fit"]["posterior"]["cred99"],
        "trials": result["fit"]["posterior"]["trials"],
        "region_label": "credible interval",
    }

    if summary["examples"] > 0:
        selection = np.random.choice(p.shape[0], replace=False, size=summary["examples"])
        result["learning_curve"]["examples"] = p[selection, :]

    return result, trace


def smoothed_learning_curve(
    observations,
    interleave=True,
    bandwidth=0.1,
    chance=0.5,
    alpha=0.05,
    kernel="gaussian",
):
    """Compute smoothed learning curve from binary responses.

    Parameters
    ----------
    observations : 1d array or tuple
        representation of observed binary responses that can be parsed by BinaryResponseSet.parse.
    interleave : bool
        if False, smooth as if there were no interleaving trials, but keep trial numbers intact
    bandwidth : scalar
        bandwidth of the smoothing kernel. Either number of trials (value larger than or equal to 1) or fraction of trials
        (value in [0,1>).
    chance : float in range [0,1]
        chance level in the task
    alpha : float
        criterion for significance under the binomial distribution
    kernel : {'gaussian', 'epanechnikov', 'uniform', 'triangular'}, opt
        smoothing kernel

    See Also
    --------
    BinaryResponseSet.parse

    Returns
    -------
    learned_trial : int
        the trial number at which the task was learned above chance
    p : 1d array
        smoothed success probability across trials
    binom : 1d array
        p-value under the binomial distribution that the success probability is above chance
    """
    from fklab.signals.smooth import smooth1d

    observations = BinaryResponseSet.parse(observations)

    response = observations["response"]
    N = len(response)
    trials = observations["trials"]
    ntrials = observations.ntrials

    # trials need to be strictly increasing and unique
    if not np.array_equal(np.unique(trials), trials):
        raise ValueError("Trials need to be unique and sorted.")

    if bandwidth < 1:
        bandwidth = bandwidth * ntrials

    if interleave:
        data = np.zeros(trials[-1] - trials[0] + 1)
        data[trials - trials[0]] = response
        n = np.zeros(trials[-1] - trials[0] + 1)
        n[trials - trials[0]] = 1
    else:
        data = response
        n = np.ones(N)

    y = smooth1d(data, bandwidth=bandwidth, unbiased=True, kernel=kernel, normalize=False)
    n = smooth1d(n, bandwidth=bandwidth, unbiased=True, kernel=kernel, normalize=False)

    p = 1 - sp.stats.binom.cdf(y, np.ceil(n), chance)
    notlearned = np.flatnonzero(p >= alpha)

    if len(notlearned) == 0:  # learned from the start
        learned_trial = trials[0]
    else:
        if interleave:
            learned_trial = trials[0] + notlearned[-1] + 1
            if learned_trial > trials[-1]:
                learned_trial = None  # never learned
        else:
            if notlearned[-1] == N - 1:
                learned_trial = None  # never learned
            else:
                learned_trial = trials[notlearned[-1] + 1]

    if interleave:
        learning_curve = (y / n)[trials - trials[0]]
        p = p[trials - trials[0]]
    else:
        learning_curve = y / n

    result = {
        "data": dict(observations),
        "options": {
            "bandwidth": bandwidth,
            "chance": chance,
            "alpha": alpha,
            "kernel": kernel,
        },
        "learning_curve": {"center": learning_curve, "trials": trials},
        "learning_trial": learned_trial,
        "other": {"binom_pvalue": p},
    }

    return result


def fsigmoid(x, baseline, target, midpoint, rate):
    return baseline + (target - baseline) / (1.0 + np.exp(-rate * (x - midpoint)))


def sigmoid_learning_curve(
    observations,
    interleave=True,
    baseline=0.5,
    target=1.0,
    rate=0.2,
    mcmc_options=None,
    summary_options=None,
):
    """Fit sigmoid learning curve.

    Parameters
    ----------
    observations : 1d array or tuple
        representation of observed binary responses that can be parsed by BinaryResponseSet.parse.
    interleave : bool
        if False, fit as if there were no interleaving trials, but keep trial numbers intact
    baseline : float in range [0,1]
        prior on the baseline (chance) probability
    target : float in range [0,1]
        prior on target (learned) probability
    rate : scalar
        lambda parameter for the exponential distribution that is set as a prior on the learning rate of the sigmoid.
        Either expressed as the fraction of trials (value in range [0,1>) or as absolute number of trials
        (value larger than or equal to 1).
    mcmc_options : {draws:1000, tune:1000, chains:2}
        parameters for MCMC sampling
    summary_options: {alpha:0.05, chance=None, examples:30}

    See Also
    --------
    BinaryResponseSet.parse

    Returns
    -------
    result : dict
        trace
    """
    data = BinaryResponseSet.parse(observations)

    ntrials = data.ntrials

    if interleave:
        x = data["trials"]
    else:
        _, x = np.unique(data["trials"], return_inverse=True)
        x = x * ntrials / np.max(x) + data.first

    if rate < 1:
        # expressed as fraction of total number of trials
        # over which response probability goes from baseline to target
        rate = (target - baseline) / (rate * ntrials)
    else:
        # expressed as number of trials
        # over which response probability goes from baseline to target
        rate = (target - baseline) / rate

    mcmc = dict(draws=1000, tune=1000, chains=2)
    if isinstance(mcmc_options, Mapping):
        mcmc.update(mcmc_options)

    summary = dict(alpha=0.01, chance=None, examples=30)
    if isinstance(summary_options, Mapping):
        summary.update(summary_options)

    result = {
        "data": dict(data),
        "options": {
            "priors": {"baseline": baseline, "target": target, "rate": rate},
            "mcmc": mcmc,
            "summary": summary_options,
        },
        "fit": {},
    }

    with pm.Model() as sigmoid_model:

        # set up priors
        baseline = pm.Beta("baseline", *beta_reparameterize(baseline))
        target = pm.Beta("target", *beta_reparameterize(target))
        midpoint = pm.Uniform("midpoint", -ntrials, ntrials)
        rate = pm.Exponential("rate", lam=1.0 / rate)
        # rate = pm.Uniform('rate', 0., 1.)
        # rate = pm.Beta('rate', *beta_reparameterize(rate))

        # compute sigmoid
        p = pm.Deterministic("p", fsigmoid(x, baseline, target, midpoint, rate))

        # Likelihood (sampling distribution) of observations
        obs = pm.Bernoulli("obs", p=p, observed=data["response"])

        # sample
        trace = pm.sample(**mcmc)

    # summarize parameters
    if not summary["chance"] is None:
        ref = {"baseline": summary["chance"], "target": summary["chance"]}
    else:
        ref = None

    result["fit"]["parameters"] = summarize_trace(
        trace,
        varnames=["baseline", "target", "midpoint", "rate"],
        alpha=summary["alpha"],
        reference=ref,
    )

    # summarize learning curve
    _, u = np.unique(data["trials"], return_index=True)
    p = trace["p"][:, u]

    result["fit"]["posterior"] = {
        "median": np.median(p, axis=0),
        "mean": np.mean(p, axis=0),
        "cred90": np.percentile(p, [5, 95], axis=0).T,
        "cred95": np.percentile(p, [2.5, 97.5], axis=0).T,
        "cred99": np.percentile(p, [0.5, 99.5], axis=0).T,
        "trials": data["trials"][u],
    }

    result["learning_curve"] = {
        "center": result["fit"]["posterior"]["median"],
        "region90": result["fit"]["posterior"]["cred90"],
        "region95": result["fit"]["posterior"]["cred95"],
        "region99": result["fit"]["posterior"]["cred99"],
        "trials": result["fit"]["posterior"]["trials"],
        "region_label": "credible interval",
    }

    if summary["examples"] > 0:
        selection = np.random.choice(p.shape[0], replace=False, size=summary["examples"])
        result["learning_curve"]["examples"] = p[selection, :]

    return result, trace


def example_behavioral_analysis(choices, outcomes=None, alpha=0.05, **kwargs):
    """Example for behavioral analysis.

    Parameters
    ----------
    choices : sequence
    outcomes : dict, optional
    alpha : float, optional

    Returns
    -------
    results : dict
    traces
    """
    import fklab.behavior.task_analysis

    ntrials = len(choices)

    if outcomes is None:
        outcomes = dict(reference="R", choice1="C1", choice2="C2", unbaited="N")

    # check if all choices are in outcomes
    if not all([x in list(outcomes.values()) for x in choices]):
        raise ValueError("Some or all choices are not defined as outcome.")

    task_patterns = fklab.behavior.task_analysis.detect_task_patterns(
        choices, fklab.behavior.task_analysis.tasks["fan-maze"], outcomes=outcomes
    )

    analyses = dict(
        avoid=["avoid_failure", "avoid_trials", 0.25, "avoidance of non-baited arm"],
        inbound=["inbound_success", "inbound_trials", 0.25, "inbound performance"],
        outbound=["outbound_success", "outbound_trials", 0.25, "outbound performance"],
        choice1=[
            "choice1_success",
            "choice1_trials",
            0.25,
            "outbound choice 1 performance",
        ],
        choice2=[
            "choice2_success",
            "choice2_trials",
            0.25,
            "outbound choice 2 performance",
        ],
        revisit=["revisit_trials", None, 0.25, "revisiting the same arm"],
    )

    result = {}

    for k, v in analyses.items():

        # construct vector with trial outcomes
        outcome = np.zeros(ntrials, dtype=np.int)
        outcome[task_patterns[v[0]]] = 1

        # select the all trials of the right type
        if not v[1] is None:
            trialindex = task_patterns[v[1]]
            outcome = outcome[trialindex]
        else:
            trialindex = None

        result[k], trace = randomwalk_learning_curve(
            outcome, baseline=v[2], summary_options={"alpha": alpha, "chance": v[2]}
        )

    return result, trace


def example_behavioral_analysis_wmaze(choices, outcomes=None, alpha=0.05, **kwargs):
    """Example for behavioral analysis with wmaze.

    Parameters
    ----------
    choices : sequence
    outcomes : dict, optional
    alpha : float, optional

    Returns
    -------
    dict

    """

    import fklab.behavior.task_analysis

    ntrials = len(choices)

    if outcomes is None:
        outcomes = dict(reference="M", choice1="L", choice2="R")

    # check if all choices are in outcomes
    if not all([x in list(outcomes.values()) for x in choices]):
        raise ValueError("Some or all choices are not defined as outcome.")

    task_patterns = fklab.behavior.task_analysis.detect_task_patterns(
        choices, fklab.behavior.task_analysis.tasks["w-maze"], outcomes=outcomes
    )

    analyses = dict(
        inbound=["inbound_success", "inbound_trials", 0.5, 50, "inbound performance"],
        outbound=["outbound_success", "outbound_trials", 0.5, 50, "outbound performance"],
        # choice1 = ['choice1_success', 'choice1_trials', 0.25, 150, 'outbound choice 1 performance'],
        # choice2 = ['choice2_success', 'choice2_trials', 0.25, 150, 'outbound choice 2 performance'],
    )

    result = {}

    for k, v in analyses.items():

        # construct vector with trial outcomes
        outcome = np.zeros(ntrials, dtype=np.int)
        outcome[task_patterns[v[0]]] = 1

        # select all trials of the right type
        if not v[1] is None:
            trialindex = task_patterns[v[1]]
            outcome = outcome[trialindex]
        else:
            trialindex = None

        result[k], trace = randomwalk_learning_curve(
            outcome, baseline=v[2], summary_options={"alpha": alpha, "chance": v[2]}
        )

    return result, trace


def plot_trial_bands(
    ntrials,
    names=None,
    label=None,
    label_style=None,
    style=None,
    style_odd=None,
    style_even=None,
    ax=None,
):
    """Plot bands corresponding to trial blocks.

    Parameters
    ----------
    ntrials : 1d or 2d array like
        either the number of trials in each block, or the
        start,end trials of each block
    names : [str,]
        a name for each trial block that can be referred to
        in the label
    label : str
        label with optional placeholders for substitution of
        the trial block name {name} and the number of trials
        {size}
    label_style, style, style_odd, style_even : dict
        dict with plotting options for the text labels and the
        trial bands (plotted using broken_barh). The style dict
        is used for all bands, and the style_odd and style_even
        dicts only for odd and even bands respectively.
    ax : matplotlib axes

    Returns
    -------
    artists : dict

    """
    ntrials = np.array(ntrials, dtype=np.int)

    if ntrials.ndim == 1:
        seg_start = np.concatenate([[0], np.cumsum(ntrials[:-1])])
        seg_len = ntrials
        seg = np.column_stack([seg_start, seg_len])
    elif ntrials.ndim == 2 and ntrials.shape[1] == 2:
        seg = ntrials
        ntrials = ntrials[:, 1] - ntrials[:, 0] + 1
        seg[:, 1] = ntrials

    seg = seg + [[-0.5, 1]]
    centers = seg[:, 0] + ntrials / 2.0

    # select odd and even segments
    seg_odd = seg[0::2, :]
    seg_even = seg[1::2, :]

    if ax is None:
        ax = plt.gca()

    label_style_ = dict(ha="center", va="bottom")
    if not label_style is None:
        label_style_.update(label_style)

    style_ = dict(alpha=0.2, linewidth=0, zorder=0)
    if not style is None:
        style_.update(style)

    style_odd_ = dict(facecolors="white")
    if not style_odd is None:
        style_odd_.update(style_odd)

    style_even_ = dict(facecolors="gray")
    if not style_even is None:
        style_even_.update(style_even)

    artists = {}

    artists["even"] = ax.broken_barh(
        seg_even, (0, 1), **dict_merge({}, style_, style_even_)
    )
    artists["odd"] = ax.broken_barh(seg_odd, (0, 1), **dict_merge({}, style_, style_odd_))

    if not label is None:

        if names is None:
            names = np.arange(seg.shape[0]) + 1

        artists["labels"] = []

        for idx, (c, g) in enumerate(zip(centers, ntrials)):
            # format group label
            lbl = label.format(name=names[idx], size=g)
            # display label
            artists["labels"].append(ax.text(c, 0, lbl, **label_style_))

    return artists


def visualize_learning_curves(
    results,
    show=None,
    ax=None,
    xlabel="trial",
    ylabel="P(success)",
    colormap="tab10",
    color=None,
    style=None,
    labels=None,
    pct=95,
    concat=False,
):
    """Plot the results of learning curve fitting.

    Parameters
    ----------
    results : dict or [dict,]
        the results of learning curve fitting as returned by
        randomwalk_learning_curve, smoothed_learning_curve or
        sigmoid_learning_curve.
    show : dict
        control which plot elements are plotted. Valid keys are
        'curve' (the learning curve), 'uncertainty' (the confidence
        band), 'examples' (sample learning curves), 'responses'
        (the observed responses) and 'legend'. By default, all but
        the examples and legend are shown.
    ax : None or matplotlib axis
        the axis to which plotting commands are directed. If None,
        then a new figure with a single axis is created.
    xlabel, ylabel : str
    labels : str or [str,]
        label for each learning curve to display in legend.
    color : list
    colormap : str
    style : dict
    pct : scalar
    concat : bool
        concat the results of learning curve, do not overlap the learning curve and stack the response.

    Returns
    -------
    artists : dict
        dictionary of matplotlib artists

    """
    # merge show argument with defaults
    show_ = dict(
        curve=True, uncertainty=True, examples=False, responses=True, legend=False
    )
    if not show is None:
        show_.update(show)

    # merge style argument with defaults
    style_ = dict(
        curve=dict(linewidth=2, zorder=3, color="_color_"),
        uncertainty=dict(
            alpha=0.2, linewidth=0, zorder=1, color="_color_", facecolor="_color_"
        ),
        examples=dict(linewidth=0.5, alpha=0.4, zorder=2, color="_color_"),
        correct=dict(color="_color_", zorder=3, linewidth=1),
        incorrect=dict(color="lightgray", zorder=3, linewidth=1),
    )
    if isinstance(style, Mapping):
        style_ = dict_merge(style_, style)

    # results is dict or iterable of dicts
    if isinstance(results, Mapping):
        results = [results]

    # check labels argument
    if labels is None:
        labels = ["curve {}".format(k + 1) for k in range(len(results))]
    elif isinstance(labels, str):
        labels = [labels]

    if len(labels) != len(results):
        raise ValueError("Incorrect number labels")

    artists = {}

    if ax is None:
        artists["figure"], ax = plt.subplots(1, 1)

    artists["axes"] = ax

    if color is None:
        cm = matplotlib.cm.get_cmap(colormap, len(results))
        norm = matplotlib.colors.Normalize(vmin=1, vmax=len(results))
        color = [cm(norm(k + 1)) for k in range(len(results))]
    elif not isinstance(color, list):
        color = [color] * len(results)

    artists["learning_curves"] = {}

    prev_trials = 0
    for idx, (result, lbl, col) in enumerate(zip(results, labels, color)):

        final_style = map_dict(lambda x: col if x == "_color_" else x, style_, dest={})

        obj = {}
        res = result["learning_curve"]

        trials = np.asarray(res["trials"])
        if concat:
            trials += prev_trials

        if show_["uncertainty"] and "region{}".format(pct) in res:
            res_pct = np.asarray(res["region{}".format(pct)]).T
            obj["fit-confidence"] = ax.fill_between(
                trials,
                res_pct[0],
                res_pct[1],
                label="{}% {}".format(pct, res["region_label"]),
                **final_style["uncertainty"]
            )

        if show_["examples"] and "examples" in res:

            obj["examples"] = [
                ax.plot(trials, example, **final_style["examples"])
                for example in res["examples"]
            ]

        if show_["curve"] and "center" in res:

            obj["fit"] = ax.plot(trials, res["center"], label=lbl, **final_style["curve"])

        if show_["responses"] and "data" in result:
            trials = np.asarray(result["data"]["trials"])
            response = np.asarray(result["data"]["response"])
            if concat:
                trials += prev_trials

            obj["correct"] = ax.eventplot(
                trials[response == 1],
                linelength=0.025,
                lineoffset=1.05 + (0.0 if concat else idx * 0.03),
                **final_style["correct"]
            )
            obj["incorrect"] = ax.eventplot(
                trials[response == 0],
                linelength=0.025,
                lineoffset=1.05 + (0.0 if concat else idx * 0.03),
                **final_style["incorrect"]
            )

        artists["learning_curves"][lbl] = obj
        prev_trials = trials[-1]

    ax.set(
        xlabel=xlabel,
        ylabel=ylabel,
        yticks=np.clip(ax.get_yticks(), 0, 1),
        ylim=(None, 1.05 + 0.03 + (0.0 if concat else len(results) * 0.03)),
    )

    if show_["legend"]:
        ax.legend()

    return artists


class BinaryResponseSet(collections.abc.Mapping):
    def __init__(self, response, trials=None, block=None, **kwargs):
        """Construct object that represents binary response in behavioral task.

        Parameters
        ----------
        response : bool array-like
            vector with correct/incorrect (1/0) responses in each trial.
        trials : int array-like
            vector with integer trial numbers corresponding to the responses.
            If not given, then trials are numbered 1..N, with N being the
            total number of responses.
        block : int or (int, int)
            first and last trial numbers. If not given, first and last trial numbers
            are set to the min/max of the trials vector. If an int scalar,
            then it sets the last trial number.
        \*\*kwargs : scalar, str or array-like
            extra attributes for each response (for example, session number). If the
            value is a scalar or str, then the same value will be set for all trials.

        """
        self._response = np.asarray(response, dtype=np.bool).ravel()

        N = len(self._response)

        if trials is None:
            self._trials = np.arange(N) + 1
        else:
            self._trials = np.asarray(trials, dtype=np.int)

        if len(self._trials) != N:
            raise ValueError("Invalid size for trials.")

        if block is None:
            self._first, self._last = np.min(self._trials), np.max(self._trials)
        elif isinstance(block, int):
            self._first, self._last = np.min(self._trials), block
        elif (
            isinstance(block, (collections.abc.Sequence, np.ndarray)) and len(block) == 2
        ):
            self._first, self._last = block
        else:
            raise ValueError("Invalid value for block.")

        if self._first > np.min(self._trials) or self._last < np.max(self._trials):
            raise ValueError("Invalid first and/or last trial in block.")

        self._extra = {}

        for key, val in kwargs.items():

            if isinstance(val, str) or not isinstance(
                val, (collections.abc.Sequence, np.ndarray)
            ):
                val = np.array([val] * N)
            else:
                val = np.array(val, copy=False).ravel()

            if len(val) != N:
                raise ValueError("Invalid size for extra key '{}''".format(key))

            self._extra[key] = val

        self.sort()

    def sort(self):

        idx = np.argsort(self._trials)
        self._response = self._response[idx]
        self._trials = self._trials[idx]

        self._extra = {key: val[idx] for key, val in self._extra.items()}

    @staticmethod
    def combine(*args, kind="concat"):
        if len(args) == 0:
            raise ValueError("Need at least one position argument.")

        r = [BinaryResponseSet.parse(x) for x in args]

        response = np.concatenate([x["response"] for x in r])
        n = [x.nresponses for x in r]

        last = np.array([x.last for x in r])

        if kind == "concat":
            offset = np.concatenate([[0], np.cumsum(last[:-1])])
            offset_repeat = np.repeat(offset, n)
        else:
            offset = offset_repeat = 0

        trials = np.concatenate([x["trials"] for x in r]) + offset_repeat
        first = np.array([x.first for x in r]) + offset
        last = last + offset

        session_ntrials = np.array([x.ntrials for x in r])
        session_trials = [(f, l) for f, l in zip(first, last)]

        keys = sorted(r[0].extra.keys())
        if not all(keys == sorted(x.extra.keys()) for x in r):
            raise ValueError("Objects do not have the same extra properties.")

        extra = {}

        for k in keys:
            extra[k] = np.concatenate([x[k] for x in r])

        if kind == "concat":
            ntrials = np.sum(session_ntrials)
        else:
            ntrials = np.max(session_ntrials)

        first, last = np.min(first), np.max(last)

        return (
            BinaryResponseSet(response, trials, (first, last), **extra),
            (session_ntrials, session_trials),
        )

    @staticmethod
    def parse(*args, **kwargs):

        n = len(args)

        if n == 1 and isinstance(args[0], BinaryResponseSet):
            return args[0]
        elif n == 1 and isinstance(args[0], collections.abc.Mapping):
            return BinaryResponseSet(**args[0])
        elif n == 0:
            return BinaryResponseSet(**kwargs)
        else:
            return BinaryResponseSet(*args)

    @property
    def nresponses(self):
        return len(self._response)

    def condense(self):
        # remove missing interleaving trials
        n = self.nresponses

        _, trials = np.unique(self._trials, return_inverse=True)

        return BinaryResponseSet(self._response.copy(), trials + 1, (1, n), **self._extra)

    def align(self):
        if self._first != 1:
            trials = self._trials - self._first + 1
            last = self._last - self._first + 1
            return BinaryResponseSet(
                self._response.copy(), trials, (1, last), **self._extra
            )
        else:
            return self

    def split(self, on):
        return {x: self.select(on, x) for x in np.unique(self._extra[on])}

    def select(self, on, val):

        selection = [x == val for x in self._extra[on]]

        response = self._response[selection]
        trials = self._trials[selection]

        extra = {key: val[selection] for key, val in self._extra.items()}

        return BinaryResponseSet(response, trials, (self._first, self._last), **extra)

    def __getitem__(self, key):
        if key in ("response", "trials", "block"):
            return getattr(self, key)
        else:
            return self._extra.__getitem__(key)

    def __len__(self):
        return 5

    def __iter__(self):
        for key in ["response", "trials", "block"]:
            yield key
        for key in self._extra:
            yield key

    @property
    def response(self):
        return self._response

    @property
    def trials(self):
        return self._trials

    @property
    def first(self):
        return self._first

    @property
    def last(self):
        return self._last

    @property
    def block(self):
        return self._first, self._last

    @property
    def ntrials(self):
        return self._last - self._first + 1

    @property
    def extra(self):
        return self._extra
