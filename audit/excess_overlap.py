"""P8.5. Null-calibrated excess overlap (PLAN P8.5, CONTEXT 8.3 D, DEC-59 (e)). NumPy only.

S is the matrix of pooled per-flight states (n x d), one row per flight, centered here. y is the label (0/1).

    V_k   the top k principal directions of S (right singular vectors of the centered S), k = OVERLAP_K.
    w     the probe direction: L2-penalized logistic regression of y on S (see `fit_logistic`).
    O(w)  ||V_k V_k' w||^2 / ||w||^2, a number in [0, 1].
    null  N_PERM_AUDIT permutations of y; the probe is fitted again on each; O of each = O_null.
    excess = O - mean(O_null);  z = excess / sd(O_null)  (sd with ddof 1).

Readings (DEC-59 (e)): S is divided by one scalar (the root of the mean column variance) before the fit. That scalar changes neither
V_k nor the direction of w; it only sets the strength of the penalty. The penalty is L2 = 1 on the sum of the log-losses
(objective: sum of log-loss + 0.5 * L2 * ||w||^2, the intercept is not penalized), the same as C = 1 in the usual library
convention. The permutations use numpy.random.default_rng(seed). If sd(O_null) is 0, z is +inf when the excess is positive and 0
otherwise.
"""
from __future__ import annotations

import numpy as np

LOGREG_L2 = 1.0
LOGREG_MAX_ITER = 100
LOGREG_TOL = 1e-9


def center_and_scale(s):
    """(S - mean) / g, with g = sqrt(mean of the column variances) (ddof 0). Returns (S_scaled, g)."""
    s = np.asarray(s, dtype=np.float64)
    if s.ndim != 2 or s.shape[0] < 3:
        raise ValueError("S needs shape (n, d) with n >= 3")
    sc = s - s.mean(axis=0, keepdims=True)
    g = float(np.sqrt((sc * sc).mean(axis=0).mean()))
    if not g > 0:
        raise ValueError("S has no variance")
    return sc / g, g


def top_directions(s_scaled, k):
    """(d, k): the top k right singular vectors of the (already centered) matrix."""
    k = int(k)
    if k < 1 or k > min(s_scaled.shape):
        raise ValueError("k must be between 1 and min(n, d)")
    _, _, vt = np.linalg.svd(s_scaled, full_matrices=False)
    return vt[:k].T


def fit_logistic(x, y, l2=LOGREG_L2, max_iter=LOGREG_MAX_ITER, tol=LOGREG_TOL):
    """Newton-Raphson for the L2-penalized logistic regression. x (n, d) already centered/scaled, y in {0, 1}. Returns (w, b).

    Objective: sum_i [log(1 + exp(z_i)) - y_i z_i] + 0.5 * l2 * ||w||^2, z = x w + b. The intercept b is not penalized.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n, d = x.shape
    xa = np.concatenate([x, np.ones((n, 1))], axis=1)
    pen = np.full(d + 1, float(l2))
    pen[-1] = 0.0
    beta = np.zeros(d + 1)
    prev = np.inf
    for _ in range(max_iter):
        z = xa @ beta
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))
        loss = float(np.sum(np.logaddexp(0.0, z) - y * z) + 0.5 * np.sum(pen * beta * beta))
        grad = xa.T @ (p - y) + pen * beta
        wgt = np.maximum(p * (1.0 - p), 1e-10)
        hess = (xa * wgt[:, None]).T @ xa + np.diag(pen)
        step = np.linalg.solve(hess, grad)
        beta = beta - step
        if abs(prev - loss) <= tol * max(1.0, abs(loss)) and float(np.max(np.abs(step))) < 1e-7:
            break
        prev = loss
    return beta[:-1], float(beta[-1])


def overlap(vk, w):
    """||V_k V_k' w||^2 / ||w||^2. 0 if w is the zero vector."""
    nw = float(w @ w)
    if nw <= 0.0:
        return 0.0
    c = vk.T @ w
    return float(c @ c) / nw


def excess_overlap(s, y, k, n_perm, seed=0, l2=LOGREG_L2):
    """The audit of one label on one set of states. Returns a dict:

    O, O_null_mean, O_null_sd, excess, z, w (unit vector, in the scaled coordinates of S), n, n_pos, k, n_perm
    """
    s_scaled, _ = center_and_scale(s)
    y = np.asarray(y).astype(np.float64)
    if y.shape != (s_scaled.shape[0],):
        raise ValueError("y needs shape (n,)")
    n_pos = int(y.sum())
    if n_pos < 1 or n_pos > y.size - 1:
        raise ValueError("y needs both labels")
    vk = top_directions(s_scaled, k)
    w, _ = fit_logistic(s_scaled, y, l2=l2)
    o = overlap(vk, w)
    rng = np.random.default_rng(seed)
    null = np.empty(int(n_perm))
    for t in range(int(n_perm)):
        wt, _ = fit_logistic(s_scaled, rng.permutation(y), l2=l2)
        null[t] = overlap(vk, wt)
    mu = float(null.mean())
    sd = float(null.std(ddof=1)) if null.size > 1 else 0.0
    excess = o - mu
    z = excess / sd if sd > 0 else (float("inf") if excess > 0 else 0.0)
    nw = float(np.sqrt(w @ w))
    return {
        "O": o,
        "O_null_mean": mu,
        "O_null_sd": sd,
        "excess": excess,
        "z": z,
        "w": (w / nw) if nw > 0 else w,
        "n": int(y.size),
        "n_pos": n_pos,
        "k": int(k),
        "n_perm": int(n_perm),
    }
