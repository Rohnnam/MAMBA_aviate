"""P8.4, P8.5, P8.11. Per-flight summaries that the audit needs: the profile for the DTW and the five operational summaries.

NumPy only. The flight data is given by a function `load_raw(master_index) -> array (T, C)` of raw values (NaN or inf = missing), so
the module has no import of the repository and the tests use made-up flights. In the repository the function is
`lambda mi: np.where(fl.nan_mask, np.nan, fl.x)` with `fl = store.load(mi)`.

For every flight (DEC-59 (d), (e)):
    duration   the number of rows (1 Hz: seconds)
    alt_mean   mean of the valid AltMSL values       ias_mean   mean of the valid IAS values
    oat_mean   mean of the valid OAT values          vspd_std   standard deviation (ddof 0) of the valid VSpd values
    profile    (DTW_POINTS, 2) z-scored AltMSL and IAS (matched_pairs.resample_profile), DEV mean and standard deviation
A summary with no valid value is NaN; a flight without a profile has ok_profile False and a zero profile.
The sigmas that the audit uses (sigma_OAT of the DEV stats file, sigma_duration of the DEV flights) come from `sigmas`.
"""
from __future__ import annotations

import numpy as np

from audit import matched_pairs as mp

SUMMARY_NAMES = ("alt_mean", "ias_mean", "oat_mean", "duration", "vspd_std")
NEEDED = ("OAT", "IAS", "VSpd", "AltMSL")


def _mean(v):
    v = v[np.isfinite(v)]
    return float(v.mean()) if v.size else float("nan")


def _std(v):
    v = v[np.isfinite(v)]
    return float(v.std()) if v.size else float("nan")


def flight_summary(x_raw, cols, n_points, dev_mean, dev_std):
    """Summaries and profile of one flight. cols: {'OAT': i, 'IAS': i, 'VSpd': i, 'AltMSL': i}. dev_mean, dev_std: dicts by name."""
    x = np.asarray(x_raw, dtype=np.float64)
    alt, ias, oat, vs = (x[:, cols[n]] for n in ("AltMSL", "IAS", "OAT", "VSpd"))
    prof = mp.resample_profile(alt, ias, n_points, dev_mean["AltMSL"], dev_std["AltMSL"], dev_mean["IAS"], dev_std["IAS"])
    return {
        "duration": float(x.shape[0]),
        "alt_mean": _mean(alt),
        "ias_mean": _mean(ias),
        "oat_mean": _mean(oat),
        "vspd_std": _std(vs),
        "profile": prof,
    }


def build_table(ids, load_raw, cols, n_points, dev_mean, dev_std, progress=None):
    """One pass over the flights. Returns a dict of arrays aligned with `ids` (in the order given)."""
    ids = [int(i) for i in ids]
    n = len(ids)
    out = {k: np.full(n, np.nan) for k in SUMMARY_NAMES}
    profile = np.zeros((n, n_points, 2), dtype=np.float64)
    ok = np.zeros(n, dtype=bool)
    for r, mi in enumerate(ids):
        s = flight_summary(load_raw(mi), cols, n_points, dev_mean, dev_std)
        for k in SUMMARY_NAMES:
            out[k][r] = s[k]
        if s["profile"] is not None:
            profile[r] = s["profile"]
            ok[r] = True
        if progress is not None and (r + 1) % 500 == 0:
            progress(r + 1, n)
    out["ids"] = np.asarray(ids, dtype=np.int64)
    out["profile"] = profile.astype(np.float32)
    out["ok_profile"] = ok
    return out


def sigmas(duration, dev_std_oat):
    """{'sigma_oat': the OAT std of the DEV stats file, 'sigma_duration': std (ddof 0) of the durations of the DEV flights}."""
    d = np.asarray(duration, dtype=np.float64)
    d = d[np.isfinite(d)]
    if d.size < 2 or not d.std() > 0 or not dev_std_oat > 0:
        raise ValueError("sigmas need at least 2 durations that differ and a positive OAT std")
    return {"sigma_oat": float(dev_std_oat), "sigma_duration": float(d.std())}


def op_matrix(table, rows=None, oat_shift=None):
    """(n, 5) matrix of OP_SUMMARIES in the PLAN order for the given rows of the table. oat_shift: (n,) raw OAT shift to add (F5)."""
    rows = np.arange(table["ids"].size) if rows is None else np.asarray(rows)
    m = np.stack([table[k][rows] for k in SUMMARY_NAMES], axis=1).astype(np.float64)
    if oat_shift is not None:
        m[:, SUMMARY_NAMES.index("oat_mean")] += np.asarray(oat_shift, dtype=np.float64)
    return m
