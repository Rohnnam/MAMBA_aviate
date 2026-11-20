"""P9.7: split conformal prediction. NumPy only (no torch).  (PLAN P9.7, D15; DEC-69.)

    lac_*   binary flag: least ambiguous classifier. Score = 1 - probability of the true class.
    aps_*   issue class: adaptive prediction sets, RANDOMIZED (DEC-69 (a)). Score = sum of the probabilities of the classes ranked above the true class
            + U * probability of the true class, U uniform on [0, 1). Classes are ranked by probability, ties by class index.
    rul_*   N-CMAPSS RUL: absolute-residual split conformal. Interval = prediction +- qhat.

The threshold qhat of a calibration set of n scores is the ceil((n + 1) * (1 - alpha))-th smallest score, and +inf if that index is above n. It gives
marginal coverage >= 1 - alpha if the calibration scores and the score of a new case are exchangeable. Nothing here knows about NGAFID or N-CMAPSS.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np

# ------------------------------------------------------------------------------------------------------------ threshold


def qhat(scores, alpha):
    """The conformal quantile of calibration scores (1-D). +inf if ceil((n + 1) (1 - alpha)) > n (the set is then everything)."""
    s = np.asarray(scores, dtype=np.float64).ravel()
    if s.size == 0 or not np.isfinite(s).all():
        raise ValueError("the calibration scores must be a non-empty array of finite numbers")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    n = s.size
    k = int(math.ceil((n + 1) * (1.0 - alpha)))
    if k > n:
        return float("inf")
    return float(np.partition(s, k - 1)[k - 1])


def rank_index(n, alpha):
    """k = ceil((n + 1) (1 - alpha)), the 1-based index of the quantile (it may be above n)."""
    return int(math.ceil((n + 1) * (1.0 - alpha)))


# ------------------------------------------------------------------------------------------------------------ randomization


def u_from_key(key, seed=0):
    """A number in [0, 1) that depends only on (seed, key): the first 53 bits of SHA-256 of "<seed>:<key>". The same flight always gets the same U,
    so a prediction set can be made again exactly (DEC-69 (a)). `key` is the flight's master index or id."""
    h = hashlib.sha256(f"{int(seed)}:{key}".encode("utf-8")).digest()
    return (int.from_bytes(h[:8], "big") >> 11) / float(1 << 53)


def u_from_keys(keys, seed=0):
    return np.array([u_from_key(k, seed) for k in keys], dtype=np.float64)


# ------------------------------------------------------------------------------------------------------------ LAC


def lac_scores(p_true):
    """1 - probability of the true class."""
    return 1.0 - np.asarray(p_true, dtype=np.float64)


def lac_sets(p, q):
    """Boolean (n, K): class c is in the set if 1 - p_c <= q. p: (n, K) probabilities."""
    return (1.0 - np.asarray(p, dtype=np.float64)) <= q


def binary_probs(p1):
    """(n, 2) probabilities [P(class 0), P(class 1)] from the probability of class 1."""
    p1 = np.asarray(p1, dtype=np.float64).ravel()
    return np.stack([1.0 - p1, p1], axis=1)


def lac_calibrate_binary(p1, y, alpha):
    """qhat for the binary flag from probabilities of class 1 and labels 0 or 1."""
    y = np.asarray(y).astype(int).ravel()
    if not set(np.unique(y)) <= {0, 1}:
        raise ValueError("binary labels must be 0 or 1")
    p1 = np.asarray(p1, dtype=np.float64).ravel()
    return qhat(lac_scores(np.where(y == 1, p1, 1.0 - p1)), alpha)


# ------------------------------------------------------------------------------------------------------------ APS


def _ranking(p):
    """(order, cum_before): class indices from the largest probability, ties by class index, and the sum of the probabilities ranked before each position."""
    p = np.asarray(p, dtype=np.float64)
    order = np.argsort(-p, axis=1, kind="stable")
    ps = np.take_along_axis(p, order, axis=1)
    cum = np.cumsum(ps, axis=1)
    return order, ps, cum - ps


def aps_scores(p, y, u):
    """Score of the true class y (0-based) of each row. p: (n, K), y: (n,), u: (n,) in [0, 1]. u = 1 gives plain APS."""
    p = np.asarray(p, dtype=np.float64)
    y = np.asarray(y).astype(int)
    u = np.asarray(u, dtype=np.float64)
    order, ps, before = _ranking(p)
    pos = np.argmax(order == y[:, None], axis=1)
    rows = np.arange(p.shape[0])
    return before[rows, pos] + u * ps[rows, pos]


def aps_sets(p, q, u):
    """Boolean (n, K). The set is the classes whose score (with this row's u) is <= q: a prefix of the ranking."""
    order, ps, before = _ranking(p)
    e = before + np.asarray(u, dtype=np.float64)[:, None] * ps
    inc_ranked = e <= q
    out = np.zeros(inc_ranked.shape, dtype=bool)
    np.put_along_axis(out, order, inc_ranked, axis=1)
    return out


def softmax(z):
    z = np.asarray(z, dtype=np.float64)
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def aps_calibrate(p, y, alpha, keys, seed=0):
    """qhat for the issue class from probabilities p (n, K), labels y (0-based) and the keys of the flights (for U)."""
    return qhat(aps_scores(p, y, u_from_keys(keys, seed)), alpha)


# ------------------------------------------------------------------------------------------------------------ RUL


def rul_calibrate(pred, y, alpha):
    """qhat of the absolute residuals |y - pred|."""
    return qhat(np.abs(np.asarray(y, dtype=np.float64) - np.asarray(pred, dtype=np.float64)), alpha)


def rul_interval(pred, q):
    pred = np.asarray(pred, dtype=np.float64)
    return pred - q, pred + q


# ------------------------------------------------------------------------------------------------------------ measures


def set_coverage(sets, y):
    """Share of rows whose true class (0-based) is in the set."""
    sets = np.asarray(sets, dtype=bool)
    y = np.asarray(y).astype(int)
    return float(sets[np.arange(sets.shape[0]), y].mean())


def set_covered(sets, y):
    sets = np.asarray(sets, dtype=bool)
    return sets[np.arange(sets.shape[0]), np.asarray(y).astype(int)]


def interval_coverage(pred, y, q):
    return float((np.abs(np.asarray(y, dtype=np.float64) - np.asarray(pred, dtype=np.float64)) <= q).mean())


def set_summary(sets, y):
    """coverage, mean set size, share of empty sets, share of sets with one class."""
    sets = np.asarray(sets, dtype=bool)
    size = sets.sum(axis=1)
    return {"coverage": set_coverage(sets, y), "mean_size": float(size.mean()), "empty_rate": float((size == 0).mean()), "single_rate": float((size == 1).mean()), "n": int(sets.shape[0])}
