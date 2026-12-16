#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Statistics for Fig. 4e: overlap in time between the decoded representations in the
hippocampus and the mPFC (all neurons, and decoders built from SWR-modulated,
-unmodulated, -excited and -inhibited neurons only).

Reconstructed in December 2026 from the saved decoded labels per time bin
(preprocessed/prediction_overlap_between_regions.pkl, key 'alltimepoints'); the
original script was lost. The real overlap values reproduce the published ones exactly.

For each session and each representation category (local, alternative choice,
upcoming choice), the overlap is the percentage of decoded time bins in which the
hippocampus and the mPFC are both classified as that category. Time bins are those
where the animal is at the centre of the maze. The shuffled overlap is the mean over
500 random circular time shifts of the hippocampal labels.
Real and shuffled overlaps are compared across sessions with a paired test; a
Shapiro-Wilk test on the differences decides between a paired t-test and a Wilcoxon
signed-rank test (as in functions/utilities.py).

Labels in the saved data: 'L' local, 'N' alternative choice (non-predictive),
'P' upcoming choice (predictive); other labels are not used here.

Run from the repository root:  python prediction_overlap_stats.py
"""

import pickle

import numpy as np
from scipy import stats

AREA = "center"
N_SHUFFLES = 500
SEED = 0  # fixed seed, so the shuffled values are reproducible

CATEGORIES = [("L", "local"), ("N", "alternative choice"), ("P", "upcoming choice")]
DECODERS = ["PFC", "SWR-modulated", "SWR-unmodulated"]

n_comparisons = len(CATEGORIES) * len(DECODERS)

with open("preprocessed/prediction_overlap_between_regions.pkl", "rb") as f:
    labels = pickle.load(f)["alltimepoints"]

rng = np.random.default_rng(SEED)
hc_sessions = labels["HC"][AREA]

# draw the circular shifts once per session, so that all decoders and categories
# use the same shuffles, independent of loop order
session_shifts = [rng.integers(1, len(hc), size=N_SHUFFLES) for hc in hc_sessions]

def pstring(p):
    returnstring = "p=" + "{0:.3f}".format(p)[1:]
    if p>=1.0:
        returnstring = "p>.999"
    if p < 0.001:
        returnstring = "p<.001"
    return returnstring


def sem(x):
    return np.std(x) / np.sqrt(len(x))

for label, name in CATEGORIES:
    print("===== hippocampus vs mPFC, "+name+" =====")
    
    for decoder in DECODERS:
    
        real, shuffled = [], []
        
        for hc, pfc, shifts in zip(hc_sessions, labels[decoder][AREA], session_shifts):
            real.append(100 * np.mean((hc == label) & (pfc == label)))
            shuffled.append(np.mean([100 * np.mean((np.roll(hc, s) == label) & (pfc == label)) for s in shifts]))
        real, shuffled = np.array(real), np.array(shuffled)
        n = len(real)
        
        #for normal distributions use a parametric test
        if stats.shapiro(real - shuffled).pvalue >= 0.05:
            t, p = stats.ttest_rel(real, shuffled)
            corrected_p = p * n_comparisons #Bonferoni correction
            test = f"paired samples t-test: t({n - 1})={t:.2f}, {pstring(corrected_p)}"
        else: #otherwise, use a non-parametric test
            res = stats.wilcoxon(real, shuffled)
            corrected_p = res.pvalue * n_comparisons #Bonferoni correction
            test = f"Wilcoxon signed-rank test: W={res.statistic:.0f}, N={n} sessions, {pstring(corrected_p)}"

        print(
            f"{decoder} decoder: M={real.mean():.2f}% of decoded time bins, SEM={sem(real):.2f} "
            f"[shuffled: M={shuffled.mean():.2f}%, SEM={sem(shuffled):.2f}]; {test}"
        )
    print(' ')
