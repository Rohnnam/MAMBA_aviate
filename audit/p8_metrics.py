"""P8. Balanced accuracy and the matched-pair drop, in NumPy (R10). DEC-59 (c).

balanced_accuracy: the mean of the recall of the two classes at the probability threshold 0.5 (probability >= 0.5 is "before"), which is
what train/metrics.py returns (scikit-learn balanced_accuracy_score without adjustment; a test compares them). NaN if a class is missing.
"""
from __future__ import annotations

import numpy as np

THRESHOLD = 0.5


def balanced_accuracy(y, prob, threshold=THRESHOLD):
    y = np.asarray(y).astype(int)
    pred = np.asarray(prob, dtype=np.float64) >= threshold
    pos, neg = y == 1, y == 0
    if not pos.any() or not neg.any():
        return float("nan")
    return 0.5 * (float(pred[pos].mean()) + float((~pred[neg]).mean()))


def auroc(y, score):
    """AUROC by the rank formula (ties get the mean rank). NaN if a class is missing."""
    y = np.asarray(y).astype(int)
    s = np.asarray(score, dtype=np.float64)
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(s.size)
    ss = s[order]
    i = 0
    while i < s.size:
        j = i
        while j + 1 < s.size and ss[j + 1] == ss[i]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def matched_pair_drop(y, prob, matched_rows):
    """BA on all flights minus BA on the flights at `matched_rows` (row indices into y). NaN if the matched set lacks a class."""
    y = np.asarray(y).astype(int)
    prob = np.asarray(prob, dtype=np.float64)
    rows = np.asarray(matched_rows, dtype=np.int64)
    if rows.size == 0:
        return float("nan")
    return balanced_accuracy(y, prob) - balanced_accuracy(y[rows], prob[rows])
