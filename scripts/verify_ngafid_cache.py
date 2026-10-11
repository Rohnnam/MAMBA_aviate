#!/usr/bin/env python
"""P2.6 and gate G2.1. Check the NGAFID cache against the manifest and against the parquet files.

G2.1: the array from parquet equals the array from the cache (exact).

What the script checks
  1. The manifest: schema, channel list, and the checksums of the header, the splits file, and the channel file.
     It lists exactly the benchmark flights of the splits file (DEV plus HOLDOUT).
  2. Each cache file: it exists, has the recorded size, and has the recorded SHA-256.
  3. G2.1. For each flight, the parquet rows are read again with pandas (the builder uses pyarrow directly),
     sorted by (Master Index, timestep), cut to float32, and compared with the cache file. The comparison is exact:
     same shape, same dtype, same bits (NaN equals NaN), same timestep column.
  4. The number of rows of each flight against the header flight_length (reported, from the manifest).

This is a comparison of bytes and values. It computes no statistic of HOLDOUT sensor values (R14).

Use --sample N to check a random set of N flights (seed 0) instead of all. A full check reads every part.

Run from the repository root:

    python scripts/verify_ngafid_cache.py
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data import ngafid as ng  # noqa: E402


def say(msg):
    print(msg, flush=True)


def check_manifest(m, names, splits, header_path, splits_path, channels_path):
    errs = []
    if m.get("schema") != ng.MANIFEST_SCHEMA:
        errs.append(f"manifest schema is {m.get('schema')!r}, expected {ng.MANIFEST_SCHEMA!r}")
    if m.get("channels") != names:
        errs.append("manifest channels differ from configs/channels_ngafid.yaml")
    for key, p in (("header", header_path), ("splits", splits_path)):
        if m[key]["sha256"] != ng.sha256_file(p):
            errs.append(f"{p} differs from the file the cache was built from")
    if m.get("channels_yaml_sha256") != ng.sha256_file(channels_path):
        errs.append("configs/channels_ngafid.yaml differs from the file the cache was built from")
    want = set(ng.benchmark_ids(splits))
    have = set(int(k) for k in m["flights"])
    if want - have:
        errs.append(f"{len(want - have)} benchmark flights are not in the manifest (first: {sorted(want - have)[:5]})")
    if have - want:
        errs.append(f"{len(have - want)} manifest flights are not benchmark flights (first: {sorted(have - want)[:5]})")
    return errs


def check_files(m, ids, cache_dir, workers=8):
    errs = []

    def one(mi):
        rows, nbytes, sha, _ = m["flights"][str(mi)]
        p = ng.cache_path(mi, cache_dir)
        if not p.is_file():
            return f"{mi}: file missing"
        if p.stat().st_size != nbytes:
            return f"{mi}: size {p.stat().st_size}, manifest {nbytes}"
        if ng.sha256_file(p) != sha:
            return f"{mi}: sha256 differs from the manifest"
        return None

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(one, ids):
            if r:
                errs.append(r)
    return errs


def pandas_flights(part, names, wanted):
    """The flights of one part by a path that does not use ng.read_part_flights: pandas, sort, group."""
    import pandas as pd

    df = pd.read_parquet(part, columns=list(names) + [ng.TS_COL, ng.ID_COL])
    if ng.ID_COL not in df.columns:
        # The real parts store Master Index as the pandas index (P1: pandas_index_columns); pandas then moves it out of the columns.
        df = df.reset_index()
    df = df[df[ng.ID_COL].isin(list(wanted))]
    df = df.sort_values([ng.ID_COL, ng.TS_COL], kind="stable")
    out = {}
    for mi, g in df.groupby(ng.ID_COL, sort=True):
        out[int(mi)] = (g[list(names)].to_numpy(dtype=np.float32), g[ng.TS_COL].to_numpy(dtype=np.int64))
    return out


def check_g21(m, ids, names, parquet_dir, cache_dir, log=say):
    """Compare parquet and cache for the given flights. Returns (n_compared, [error strings])."""
    by_part = {}
    for mi in ids:
        by_part.setdefault(m["parts"][m["flights"][str(mi)][3]], []).append(mi)
    errs, n = [], 0
    for k, (pname, mis) in enumerate(sorted(by_part.items(), key=lambda kv: ng.natural_key(kv[0]))):
        got = pandas_flights(Path(parquet_dir) / pname, names, mis)
        for mi in mis:
            if mi not in got:
                errs.append(f"{mi}: not in {pname}")
                continue
            xp, tp = got[mi]
            try:
                xc, tc = ng.read_cache_file(ng.cache_path(mi, cache_dir))
            except Exception as e:  # unreadable file
                errs.append(f"{mi}: cache file cannot be read: {e}")
                continue
            n += 1
            if xc.dtype != np.float32 or xc.shape != xp.shape:
                errs.append(f"{mi}: cache array {xc.dtype}{xc.shape}, parquet {xp.dtype}{xp.shape}")
            elif not np.array_equal(xc, xp, equal_nan=True):
                bad = int((~((xc == xp) | (np.isnan(xc) & np.isnan(xp)))).sum())
                errs.append(f"{mi}: {bad} values differ")
            elif not np.array_equal(tc, tp):
                errs.append(f"{mi}: timestep differs")
        if (k + 1) % 25 == 0:
            log(f"  G2.1: {k + 1}/{len(by_part)} parts compared")
    return n, errs


def verify(
    *,
    parquet_dir=None,
    cache_dir=None,
    manifest_path=None,
    header_path=None,
    splits_path=None,
    channels_path=None,
    sample=None,
    seed=0,
    log=say,
):
    """Run all checks. Return {'ok': bool, 'errors': [...], 'n_flights': int, 'n_compared': int, 'info': [...], 'checked_ids': [...]}."""
    parquet_dir = Path(parquet_dir or ng.PARQUET_DIR)
    cache_dir = Path(cache_dir or ng.CACHE_DIR)
    manifest_path = Path(manifest_path or ng.MANIFEST_JSON)
    header_path = Path(header_path or ng.HEADER_CSV)
    splits_path = Path(splits_path or ng.SPLITS_JSON)
    channels_path = Path(channels_path or ng.CHANNELS_YAML)

    res = {"ok": False, "errors": [], "n_flights": 0, "n_compared": 0, "info": [], "checked_ids": []}
    if not manifest_path.is_file():
        res["errors"].append(f"{manifest_path} is missing. Run scripts/build_ngafid_cache.py first.")
        return res
    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    names, _ = ng.load_channels(channels_path)
    splits = ng.load_splits(splits_path)
    errs = check_manifest(m, names, splits, header_path, splits_path, channels_path)
    res["errors"] += errs
    all_ids = sorted(int(k) for k in m["flights"])
    if sample:
        rng = np.random.default_rng(seed)
        ids = sorted(int(i) for i in rng.choice(all_ids, size=min(int(sample), len(all_ids)), replace=False))
    else:
        ids = all_ids
    res["n_flights"] = len(ids)
    res["checked_ids"] = ids
    log(f"manifest: {len(all_ids)} flights. Checking {len(ids)}.")
    if errs:
        return res

    log("files: size and checksum ...")
    res["errors"] += check_files(m, ids, cache_dir)
    log("G2.1: parquet against cache ...")
    n, e = check_g21(m, ids, names, parquet_dir, cache_dir, log)
    res["n_compared"] = n
    res["errors"] += e

    s = m["structure"]
    res["info"].append(
        f"rows differ from header flight_length in {s['n_rows_differ_from_header_length']} flights; "
        f"timestep not contiguous in {s['n_ts_not_contiguous']}, repeated in {s['n_ts_duplicate']}"
    )
    res["info"].append(f"DEV: {m['dev_sensor_stats']['n_inf']} inf values")
    res["ok"] = not res["errors"] and n == len(ids)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parquet-dir", default=str(ng.PARQUET_DIR))
    ap.add_argument("--cache-dir", default=str(ng.CACHE_DIR))
    ap.add_argument("--sample", type=int, default=None, help="check N random flights (seed 0) instead of all")
    a = ap.parse_args()
    r = verify(parquet_dir=a.parquet_dir, cache_dir=a.cache_dir, sample=a.sample)
    for line in r["info"]:
        say(line)
    if r["ok"]:
        say(f"G2.1 PASS: {r['n_compared']} flights compared, 0 differences. Files match the manifest.")
        sys.exit(0)
    say(f"G2.1 FAIL: {len(r['errors'])} problems. First ones:")
    for e in r["errors"][:20]:
        say("   " + e)
    sys.exit(1)


if __name__ == "__main__":
    main()
