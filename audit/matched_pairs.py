"""P8.4. Matched-profile pairs (PLAN P8.4, CONTEXT 8.3 C, DEC-59 (d)). NumPy only. No new dependency.

For each before-flight the matched after-flight is the one of the same group with the smallest

    D = DTW(z-scored AltMSL and IAS, resampled to DTW_POINTS) / DTW_POINTS + |dOAT| / sigma_OAT + |dduration| / sigma_duration

Readings (DEC-59 (d)):
  * The profile of a flight is its AltMSL and IAS traces. A missing value is carried forward; a missing value before the first
    valid one takes the first valid one. The trace is cut at DTW_POINTS equal steps of the row index (linear interpolation), then
    z-scored with the DEV mean and standard deviation of that channel. A flight with no valid value in AltMSL or IAS has no profile.
  * DTW: local cost = Euclidean distance between the two 2-D points; steps (i-1, j-1), (i-1, j), (i, j-1); no window; the cost is
    the value in the corner of the table. The sum is divided by DTW_POINTS.
  * OAT of a flight = the mean of its valid OAT values (raw units). Duration = the number of rows (1 Hz, so seconds).
    sigma_OAT = the standard deviation of the OAT channel of the DEV stats file (the sigma that F5 uses), sigma_duration = the
    standard deviation of the duration of the DEV flights.
  * Keep the pair of a before-flight when its minimum D is at or below the MATCH_KEEP_QUANTILE quantile (numpy default, linear) of
    all minimum D values. An after-flight can be the match of more than one before-flight. The matched set of flights = the unique
    before-flights and unique after-flights of the kept pairs.

The DTW part depends on AltMSL and IAS only, so one DTW table per set of flights serves every planted condition that does not change
those two channels (F5 changes OAT, F7 changes other channels; F6 removes flights, which only takes rows and columns away).
`dtw_table` is the big computation (about 1.3 million pairs for one VAL fold); `combine` and `select_pairs` are cheap.
"""
from __future__ import annotations

import numpy as np


# ------------------------------------------------------------------------------------------------ profiles
def _fill(v):
    """Forward fill, then back fill the leading gap. Returns None when no value is finite."""
    v = np.asarray(v, dtype=np.float64)
    ok = np.isfinite(v)
    if not ok.any():
        return None
    idx = np.where(ok, np.arange(v.size), 0)
    np.maximum.accumulate(idx, out=idx)
    out = v[idx]
    first = int(np.argmax(ok))
    out[:first] = v[first]
    return out


def resample_profile(alt, ias, n_points, alt_mean, alt_std, ias_mean, ias_std):
    """(n_points, 2) float64: z-scored AltMSL and IAS at n_points equal steps of the row index. None if a channel has no valid value."""
    a = _fill(alt)
    s = _fill(ias)
    if a is None or s is None or a.size != s.size or a.size < 1:
        return None
    pos = np.linspace(0.0, a.size - 1, int(n_points))
    grid = np.arange(a.size, dtype=np.float64)
    pa = (np.interp(pos, grid, a) - alt_mean) / alt_std
    ps = (np.interp(pos, grid, s) - ias_mean) / ias_std
    return np.stack([pa, ps], axis=1)


# ------------------------------------------------------------------------------------------------ DTW
def dtw_cost(a, b):
    """Reference DTW of two (n, 2) and (m, 2) arrays. Plain double loop. Cost in the corner of the table (not divided)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    n, m = a.shape[0], b.shape[0]
    c = np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(axis=2))
    d = np.full((n + 1, m + 1), np.inf)
    d[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = c[i - 1, j - 1] + min(d[i - 1, j - 1], d[i - 1, j], d[i, j - 1])
    return float(d[n, m])


def _dtw_batch(a, b):
    """DTW of P pairs at once. a and b: (P, n, 2) float arrays of the same n. Returns (P,) float64 costs (not divided).

    The table is filled along anti-diagonals (the cells of one anti-diagonal do not depend on each other), and only the last
    three anti-diagonals are kept. The pairs are on the last axis, so every step works on contiguous slices.
    """
    p, n, _ = a.shape
    dt = a.dtype
    at = np.ascontiguousarray(a.transpose(1, 2, 0))  # (n, 2, P)
    bt = np.ascontiguousarray(b.transpose(1, 2, 0))
    inf = np.array(np.inf, dtype=dt)
    e2 = np.full((n + 1, p), inf, dtype=dt)  # anti-diagonal k-2; entry i is the cell (i, k-2-i)
    e1 = np.full((n + 1, p), inf, dtype=dt)  # anti-diagonal k-1
    e0 = np.full((n + 1, p), inf, dtype=dt)
    e2[0] = 0.0  # the cell (0, 0) is on anti-diagonal 0
    for k in range(2, 2 * n + 1):
        lo = max(1, k - n)
        hi = min(n, k - 1)
        diff = at[lo - 1 : hi] - bt[k - hi - 1 : k - lo][::-1]  # a[i-1] - b[j-1] for i = lo..hi, j = k-i
        cost = np.sqrt(diff[:, 0] * diff[:, 0] + diff[:, 1] * diff[:, 1])
        best = np.minimum(np.minimum(e2[lo - 1 : hi], e1[lo - 1 : hi]), e1[lo : hi + 1])
        e0.fill(inf)
        e0[lo : hi + 1] = cost + best
        e2, e1, e0 = e1, e0, e2
    return e1[n].astype(np.float64)


def dtw_table(before, after, chunk_pairs=256, dtype=np.float64, progress=None):
    """DTW cost table (not divided) between every before profile and every after profile.

    before: (nb, n, 2), after: (na, n, 2). Returns (nb, na) float64. `progress(done, total)` is called after each chunk.
    """
    before = np.asarray(before, dtype=dtype)
    after = np.asarray(after, dtype=dtype)
    nb, na = before.shape[0], after.shape[0]
    out = np.empty((nb, na), dtype=np.float64)
    total = nb * na
    flat = 0
    ii = np.repeat(np.arange(nb), na)
    jj = np.tile(np.arange(na), nb)
    while flat < total:
        sl = slice(flat, min(flat + chunk_pairs, total))
        costs = _dtw_batch(before[ii[sl]], after[jj[sl]])
        out[ii[sl], jj[sl]] = costs
        flat = sl.stop
        if progress is not None:
            progress(flat, total)
    return out


# ------------------------------------------------------------------------------------------------ the distance and the pairs
def combine(dtw, oat_before, oat_after, dur_before, dur_after, sigma_oat, sigma_dur, n_points):
    """D (nb, na) = dtw / n_points + |dOAT| / sigma_oat + |dduration| / sigma_dur."""
    dtw = np.asarray(dtw, dtype=np.float64)
    ob = np.asarray(oat_before, dtype=np.float64)
    oa = np.asarray(oat_after, dtype=np.float64)
    db = np.asarray(dur_before, dtype=np.float64)
    da = np.asarray(dur_after, dtype=np.float64)
    if not (sigma_oat > 0 and sigma_dur > 0):
        raise ValueError("sigma_oat and sigma_dur must be positive")
    return dtw / float(n_points) + np.abs(ob[:, None] - oa[None, :]) / sigma_oat + np.abs(db[:, None] - da[None, :]) / sigma_dur


def select_pairs(dist, keep_quantile):
    """For each before-flight (row) the after-flight (column) with the smallest D (first on a tie).

    Returns dict: j (nb,) the chosen column, dmin (nb,), threshold (the quantile of dmin), keep (nb,) bool (dmin <= threshold).
    A row with no finite D (NaN everywhere) is never kept.
    """
    dist = np.asarray(dist, dtype=np.float64)
    if dist.ndim != 2 or dist.shape[1] == 0:
        raise ValueError("dist needs shape (nb, na) with na >= 1")
    d = np.where(np.isfinite(dist), dist, np.inf)
    j = np.argmin(d, axis=1)
    dmin = d[np.arange(d.shape[0]), j]
    finite = np.isfinite(dmin)
    if not finite.any():
        return {"j": j, "dmin": dmin, "threshold": float("nan"), "keep": np.zeros(d.shape[0], dtype=bool)}
    thr = float(np.quantile(dmin[finite], keep_quantile))
    keep = finite & (dmin <= thr)
    return {"j": j, "dmin": dmin, "threshold": thr, "keep": keep}


def matched_flights(sel):
    """(before_rows, after_cols): the unique rows and unique columns of the kept pairs, both sorted."""
    keep = sel["keep"]
    rows = np.flatnonzero(keep)
    cols = np.unique(sel["j"][keep])
    return rows, cols
