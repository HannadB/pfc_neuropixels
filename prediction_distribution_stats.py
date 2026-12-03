#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Statistics for Fig. 4d: distribution of decoded probabilities of the upcoming
versus the alternative choice while the animal is at the centre of the maze.

Reconstructed in December 2026 from the saved outputs
(preprocessed/prediction_distribution*.pkl); the original analysis script was lost.

For each decoding model (all mPFC neurons, SWR-modulated, SWR-unmodulated):
  - two-way repeated-measures ANOVA, factors maze bin (10) x prediction category
    (upcoming vs alternative), subject = session, with Greenhouse-Geisser correction
  - post-hoc paired t-tests per maze bin, Bonferroni-corrected for the number of bins

Requires: numpy, pandas, scipy, pingouin
"""

import pickle
import warnings

import numpy as np
import pandas as pd
import pingouin as pg
from scipy import stats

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

    aov = pg.rm_anova(
        data=long_format(up, alt),
        dv="probability",
        within=["bin", "category"],
        subject="session",
        correction=True,
    )
    for _, r in aov.iterrows():
        p_gg = r.get("p_GG_corr", r.get("p-GG-corr", np.nan))
        p_unc = r.get("p_unc", r.get("p-unc"))
        print(
            f"{r['Source']:>15}: F({int(r['ddof1'])},{int(r['ddof2'])}) = {r['F']:.2f}, "
            f"p = {p_unc:.4f}, Greenhouse-Geisser p = {p_gg:.4f}, "
            f"generalised eta2 = {r['ng2']:.3f}"
        )

    print("  post-hoc paired t-tests per maze bin (Bonferroni):")
    for b in range(n_bins):
        t, p = stats.ttest_rel(up[:, b], alt[:, b])
        print(
            f"    bin {b}: upcoming M = {up[:, b].mean():.4f}, "
            f"alternative M = {alt[:, b].mean():.4f}, "
            f"t({n_sessions - 1}) = {t:.2f}, p_bonf = {min(1.0, p * n_bins):.4f}"
        )
