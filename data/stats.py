"""P2.3 to P2.5. Per-channel mean and standard deviation, and the files that hold them.

The statistics of a set of flights come from one pass over per-flight moments (count, mean, sum of squared
deviations). Moments are merged with the pairwise rule of Chan et al. All sums are float64.

What counts as a value: every finite entry of the array. NaN and inf are missing and are left out.
The standard deviation is the population value (ddof = 0): sqrt(M2 / n). A channel with no value at all gets mean 0 and
std 1 (the file records n_valid = 0, so a reader can see it).

The file (schema ngafid_stats/1) lists the flights that it used. G2.3 checks that this list is the TRAIN part of the fold.
NaN-free normalization is `normalize()` in data/ngafid.py. The floor STD_FLOOR keeps a constant channel from dividing by 0.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

STATS_SCHEMA = "ngafid_stats/1"
STD_FLOOR = 1e-6
METHOD = (
    "pooled finite values of the cached float32 arrays; float64 accumulation; "
    "per-flight moments merged pairwise (Chan et al.); population std (ddof=0)"
)


def flight_moments(x):
    """Moments of one array (T, C) of one flight: n (C,), mean (C,), m2 (C,). Missing values are left out."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("x must be 2-D (rows, channels)")
    ok = np.isfinite(x)
    n = ok.sum(axis=0).astype(np.int64)
    safe_n = np.maximum(n, 1)
    mean = np.where(ok, x, 0.0).sum(axis=0) / safe_n
    d = np.where(ok, x - mean, 0.0)
    m2 = (d * d).sum(axis=0)
    mean = np.where(n > 0, mean, 0.0)
    return n, mean, m2


def merge_moments(a, b):
    """Merge two (n, mean, m2) triples. Either may have n = 0 in some channels."""
    na, ma, qa = a
    nb, mb, qb = b
    n = na + nb
    safe = np.maximum(n, 1)
    delta = mb - ma
    mean = np.where(n > 0, ma + delta * (nb / safe), 0.0)
    m2 = qa + qb + delta * delta * (na * nb / safe)
    return n, mean, m2


def empty_moments(n_channels):
    return np.zeros(n_channels, dtype=np.int64), np.zeros(n_channels), np.zeros(n_channels)


def combine(moments):
    """Merge a sequence of (n, mean, m2) triples in the order given."""
    it = iter(moments)
    try:
        acc = next(it)
    except StopIteration:
        raise ValueError("no flights")
    for m in it:
        acc = merge_moments(acc, m)
    return acc


def finalize(n, mean, m2):
    """(mean, std). A channel with n = 0 gets mean 0 and std 1."""
    n = np.asarray(n)
    std = np.sqrt(np.where(n > 0, m2 / np.maximum(n, 1), 1.0))
    mean = np.where(n > 0, mean, 0.0)
    return mean, std


def sha256_file(path, chunk=1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------- the stats file
def stats_record(*, kind, fold, channels, n, mean, std, flight_ids, groups, source):
    """The dict that is written to data/stats/*.json."""
    return {
        "schema": STATS_SCHEMA,
        "kind": kind,  # dev_fold | random_fold | alldev | ncmapss_train
        "fold": fold,
        "method": METHOD,
        "std_floor": STD_FLOOR,
        "channels": list(channels),
        "n_valid": [int(v) for v in n],
        "mean": [float(v) for v in mean],
        "std": [float(v) for v in std],
        "n_flights": len(flight_ids),
        "train_groups": groups,  # NGAFID: the predefined folds that the flights come from. None for random folds.
        "train_flight_ids": sorted(int(i) for i in flight_ids),
        "source": source,
    }


def write_json_atomic(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, sort_keys=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_stats(path):
    """Read a stats file. Returns the dict with numpy arrays for mean and std."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    if d.get("schema") != STATS_SCHEMA:
        raise ValueError(f"{path}: schema is {d.get('schema')!r}, expected {STATS_SCHEMA!r}")
    d["mean"] = np.asarray(d["mean"], dtype=np.float64)
    d["std"] = np.asarray(d["std"], dtype=np.float64)
    if not (len(d["channels"]) == d["mean"].size == d["std"].size == len(d["n_valid"])):
        raise ValueError(f"{path}: channel, mean, std, and n_valid lengths differ")
    return d
