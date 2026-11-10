"""P8.5. Preconditions of the excess-overlap test (PLAN P8.5, CONTEXT 8.3 D, DEC-59 (e)). NumPy only.

    R_eff  exp(-sum p_i log p_i), p_i = lambda_i / sum(lambda), lambda = the eigenvalues of the covariance of S.
    loudness ratio  Var(S u_s) / Var(S u_c)
        u_c  the unit probe direction (w / ||w||)
        u_s  the top left singular vector of the ridge map B from S to the operational summaries OP_SUMMARIES.
             B has shape (d, 5) (R is d-dimensional); B = U diag(sigma) V'; u_s = U[:, 0].

Readings (DEC-59 (e)): the five summaries are z-scored per column before the ridge. The ridge has an unpenalized intercept. S is
centered and divided by one scalar (as in excess_overlap). The penalty alpha is the one of RIDGE_ALPHAS = logspace(-3, 3, 13)
with the smallest summed leave-one-out squared error (closed form with the hat matrix; first alpha wins a tie). The map is
reported in the coordinates of S, so Var(S u_s) is a variance of the states themselves.
"""
from __future__ import annotations

import numpy as np

from audit.excess_overlap import center_and_scale

RIDGE_ALPHAS = [float(v) for v in np.logspace(-3, 3, 13)]


def effective_rank_from_eigenvalues(lam):
    """exp(-sum p log p), p = lam / sum(lam). Negative eigenvalues (rounding) are set to 0; 0 log 0 = 0."""
    lam = np.clip(np.asarray(lam, dtype=np.float64), 0.0, None)
    tot = lam.sum()
    if not tot > 0:
        return 0.0
    p = lam / tot
    nz = p > 0
    return float(np.exp(-np.sum(p[nz] * np.log(p[nz]))))


def effective_rank(s):
    """R_eff of the covariance of the rows of S."""
    s = np.asarray(s, dtype=np.float64)
    sc = s - s.mean(axis=0, keepdims=True)
    sv = np.linalg.svd(sc, compute_uv=False)
    return effective_rank_from_eigenvalues(sv * sv)


def _zscore_columns(t):
    t = np.asarray(t, dtype=np.float64)
    sd = t.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    return (t - t.mean(axis=0)) / sd


def ridge_map(s_scaled, t_z, alphas=RIDGE_ALPHAS):
    """Ridge map from the centered S (n, d) to the z-scored targets (n, q). Returns (B (d, q), alpha).

    alpha = the one of `alphas` with the smallest summed leave-one-out squared error. With an unpenalized intercept the leave-one-out
    residual of row i is e_i / (1 - h_ii), h_ii = 1/n + the ridge hat value of the centered problem.
    """
    n, d = s_scaled.shape
    tc = t_z - t_z.mean(axis=0, keepdims=True)
    u, sv, vt = np.linalg.svd(s_scaled, full_matrices=False)
    utt = u.T @ tc
    best = (np.inf, None)
    for a in alphas:
        f = sv * sv / (sv * sv + a)
        fit = u @ (f[:, None] * utt)
        h = 1.0 / n + (u * u * f[None, :]).sum(axis=1)
        loo = (tc - fit) / (1.0 - h)[:, None]
        sse = float((loo * loo).sum())
        if sse < best[0]:
            best = (sse, a)
    a = best[1]
    b = vt.T @ ((sv / (sv * sv + a))[:, None] * utt)
    return b, float(a)


def op_direction(s, op_summaries, alphas=RIDGE_ALPHAS):
    """u_s (unit vector in the scaled coordinates of S) and the alpha used. op_summaries: (n, 5) raw values, one row per flight."""
    s_scaled, _ = center_and_scale(s)
    t_z = _zscore_columns(op_summaries)
    b, a = ridge_map(s_scaled, t_z, alphas)
    u, sv, _ = np.linalg.svd(b, full_matrices=False)
    return u[:, 0], a


def loudness_ratio(s, u_s, u_c):
    """Var(S u_s) / Var(S u_c) on the centered, scaled S. inf if the denominator is 0 and the numerator is not; nan if both are 0."""
    s_scaled, _ = center_and_scale(s)
    vs = float(np.var(s_scaled @ u_s))
    vc = float(np.var(s_scaled @ u_c))
    if vc > 0:
        return vs / vc
    return float("inf") if vs > 0 else float("nan")


def preconditions(s, op_summaries, w, alphas=RIDGE_ALPHAS):
    """Both numbers at once. w: the probe direction in the scaled coordinates of S (excess_overlap returns it as 'w')."""
    u_s, alpha = op_direction(s, op_summaries, alphas)
    nw = float(np.sqrt(w @ w))
    u_c = w / nw if nw > 0 else w
    return {"r_eff": effective_rank(s), "loudness": loudness_ratio(s, u_s, u_c), "ridge_alpha": alpha}
