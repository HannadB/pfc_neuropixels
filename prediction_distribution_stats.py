#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Statistics for Fig. 4d: distribution of decoded probabilities of the upcoming
versus the alternative choice while the animal is at the centre of the maze.

Reconstructed in December 2026 from the saved outputs
(preprocessed/prediction_distribution*.pkl); the original analysis script was lost.

For each decoding model (all mPFC neurons and each SWR-modulation class):
  - two-way repeated-measures ANOVA, factors maze bin (10) x prediction category
    (upcoming vs alternative), subject = session, with Greenhouse-Geisser
    correction for the factors with more than two levels
  - post-hoc paired t-tests per maze bin, Bonferroni-corrected for the number of bins

Run from the repository root:  python prediction_distribution_stats.py
"""

import pickle
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.anova import AnovaRM

warnings.filterwarnings("ignore")

FILES = {
    "all mPFC neurons": "preprocessed/prediction_distribution.pkl",
    "SWR-modulated": "preprocessed/prediction_distribution_SWR-modulatedNEW.pkl",
    "SWR-excited": "preprocessed/prediction_distribution_SWR-excited.pkl",
    "SWR-inhibited": "preprocessed/prediction_distribution_SWR-inhibited.pkl",
    "SWR-unmodulated": "preprocessed/prediction_distribution_SWR-unmodulatedNEW.pkl",
}

# keys in the saved dictionaries: [trials][learning stage][rule][maze segment]
TRIALS, STAGE, RULE, SEGMENT = "all", "all", "all", "center"


def load(path):
    with open(path, "rb") as f:
        d = pickle.load(f)
    leaf = d[TRIALS][STAGE][RULE][SEGMENT]
    up = np.array(leaf["upcoming"], dtype=float)  # sessions x maze bins
    alt = np.array(leaf["alternative"], dtype=float)
    keep = ~(np.isnan(up).any(axis=1) | np.isnan(alt).any(axis=1))
    return up[keep], alt[keep]


def gg_epsilon(m):
    """Greenhouse-Geisser epsilon for a sessions x levels matrix."""
    k = m.shape[1]
    centre = np.eye(k) - 1.0 / k
    s = centre @ np.cov(m, rowvar=False) @ centre
    return np.trace(s) ** 2 / ((k - 1) * np.sum(s ** 2))


def long_format(up, alt):
    n_sessions, n_bins = up.shape
    rows = [
        (s, b, cat, arr[s, b])
        for cat, arr in (("upcoming", up), ("alternative", alt))
        for s in range(n_sessions)
        for b in range(n_bins)
    ]
    return pd.DataFrame(rows, columns=["session", "bin", "category", "probability"])


for label, path in FILES.items():
    up, alt = load(path)
    n_sessions, n_bins = up.shape
    print(f"\n===== {label}: N = {n_sessions} sessions, {n_bins} maze bins =====")

    table = AnovaRM(
        long_format(up, alt), "probability", "session", within=["bin", "category"]
    ).fit().anova_table

    # epsilon per effect: bin (mean over categories), category (2 levels: 1), interaction (difference)
    epsilons = {"bin": gg_epsilon((up + alt) / 2), "category": 1.0, "bin:category": gg_epsilon(up - alt)}

    for effect, row in table.iterrows():
        F, df1, df2 = row["F Value"], row["Num DF"], row["Den DF"]
        eps = epsilons[effect]
        p_gg = stats.f.sf(F, eps * df1, eps * df2)
        partial_eta2 = F * df1 / (F * df1 + df2)
        print(
            f"{effect:>13}: F({int(df1)},{int(df2)}) = {F:.2f}, p = {row['Pr > F']:.4f}, "
            f"Greenhouse-Geisser epsilon = {eps:.2f}, p_GG = {p_gg:.4f}, "
            f"partial eta2 = {partial_eta2:.3f}"
        )

    print("  post-hoc paired t-tests per maze bin (Bonferroni):")
    for b in range(n_bins):
        t, p = stats.ttest_rel(up[:, b], alt[:, b])
        print(
            f"    bin {b}: upcoming M = {up[:, b].mean():.4f}, "
            f"alternative M = {alt[:, b].mean():.4f}, "
            f"t({n_sessions - 1}) = {t:.2f}, p_bonf = {min(1.0, p * n_bins):.4f}"
        )
