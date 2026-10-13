#!/usr/bin/env python
"""P2.3 to P2.5. Per-channel mean and standard deviation of the NGAFID channels. Writes data/stats/*.json.

Reads    data/cache/ngafid/<master_index>.npz   (DEV flights only. HOLDOUT files are not opened. R14.)
         data/cache/ngafid.manifest.json        (checks that the cache is the one of the current header and splits)
Writes   data/stats/ngafid_fold<k>.json         k = 0..3   TRAIN part of DEV fold k (predefined folds)      P2.3, P2.4
         data/stats/ngafid_randfold<k>.json     k = 0..3   TRAIN part of RANDOM fold k (leakage runs)       see note
         data/stats/ngafid_alldev.json                     all DEV flights                                   P2.5

Each file lists the flights that it used (`train_flight_ids`) and the groups they come from (`train_groups`).
G2.3 checks that this list is the TRAIN part of the fold and nothing else.

How the numbers are made
  * Value = a finite entry of the cached float32 array. NaN and inf are left out. Nothing is filled before the statistics.
  * One pass over the DEV flights makes (n, mean, M2) per flight and channel in float64. The files merge these in the
    order of the flight id (Chan et al.). Standard deviation = sqrt(M2 / n) (population value, ddof 0).
  * The pass saves its work in <cache>/_moments.npz every 500 flights. A stop resumes from the saved flights.
  * The all-DEV file is checked by a second method: two passes over the arrays (mean, then the squared deviations).

Note: PLAN P2.3 asks for statistics "from the TRAIN part of each fold". The RANDOM folds (P1.12) are folds. P3 trains
A0 on them (Table P3-A). They get their own files in the same way.
The file data/raw/ngafid/2days/stats.csv ships with the dataset. The script prints it next to the new numbers for
information. Nothing is taken from it.

An existing file that differs from the new output is not replaced unless --force is given.

Run from the repository root:

    python scripts/make_stats_ngafid.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data import ngafid as ng  # noqa: E402
from data import stats as st  # noqa: E402

PARTIAL = "_moments.npz"


class Stop(Exception):
    pass


def say(msg):
    print(msg, flush=True)


# ------------------------------------------------------------------------------------------------ cache check
def check_manifest(manifest_path, store, header_path, splits_path, channels_path):
    """The manifest must match the current header, splits, and channels. Returns the manifest dict."""
    mp = Path(manifest_path)
    if not mp.is_file():
        raise Stop(f"the cache manifest {mp} is missing. Run scripts/build_ngafid_cache.py first.")
    m = json.loads(mp.read_text(encoding="utf-8"))
    if m.get("schema") != ng.MANIFEST_SCHEMA:
        raise Stop(f"{mp}: schema {m.get('schema')!r}, expected {ng.MANIFEST_SCHEMA!r}")
    if m["channels"] != store.channels:
        raise Stop("the cache was built with other channels than configs/channels_ngafid.yaml")
    for key, p in (("header", header_path), ("splits", splits_path)):
        if m[key]["sha256"] != ng.sha256_file(p):
            raise Stop(f"{p} changed after the cache was built (manifest {key} checksum differs)")
    if m["channels_yaml_sha256"] != ng.sha256_file(channels_path):
        raise Stop("configs/channels_ngafid.yaml changed after the cache was built")
    missing = [i for i in store.dev if str(i) not in m["flights"]]
    if missing:
        raise Stop(f"{len(missing)} DEV flights are not in the manifest (first: {missing[:5]})")
    return m


# ------------------------------------------------------------------------------------------------ moments pass
def _save_partial(path, ids, arrs, sig):
    n, mean, m2 = arrs
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, ids=np.asarray(ids, dtype=np.int64), n=np.asarray(n), mean=np.asarray(mean), m2=np.asarray(m2), sig=np.array(sig))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _load_partial(path, sig, wanted):
    path = Path(path)
    if not path.is_file():
        return {}
    try:
        with np.load(path, allow_pickle=False) as z:
            if str(z["sig"]) != sig:
                return {}
            # Read each array ONE time. z["n"] reads the whole array from the file at every access, and z["n"][k] is a view
            # that keeps that whole array alive. Inside the loop this needed (flights)^2 memory: about 44 GB for 9156 flights.
            ids, n, mean, m2 = z["ids"], z["n"], z["mean"], z["m2"]
        return {int(i): (n[k].copy(), mean[k].copy(), m2[k].copy()) for k, i in enumerate(ids) if int(i) in wanted}
    except Exception:
        return {}  # an unreadable partial file is our own work file: compute again


def flight_moments_pass(ids, cache_dir, manifest, n_channels, work_dir, log=say, checkpoint_every=500):
    """{id: (n, mean, m2)} for the given flights, resumable."""
    ids = sorted(int(i) for i in ids)
    sig = ng.sha256_bytes(json.dumps({"flights": {str(i): manifest["flights"][str(i)][2] for i in ids}}, sort_keys=True).encode())
    partial = Path(work_dir) / PARTIAL
    out = _load_partial(partial, sig, set(ids))
    if out:
        log(f"resuming: {len(out)} of {len(ids)} flights are already done")
    t0, since, start = time.time(), 0, len(out)

    def dump():
        order = sorted(out)
        _save_partial(partial, order, (np.stack([out[i][0] for i in order]), np.stack([out[i][1] for i in order]), np.stack([out[i][2] for i in order])), sig)

    for i in ids:
        if i in out:
            continue
        x, _ = ng.read_cache_file(ng.cache_path(i, cache_dir))
        if x.shape[0] != manifest["flights"][str(i)][0] or x.shape[1] != n_channels:
            raise Stop(f"flight {i}: the file does not match the manifest")
        out[i] = st.flight_moments(x)
        since += 1
        if since >= checkpoint_every:
            dump()
            since = 0
            rate = (len(out) - start) / max(time.time() - t0, 1e-9)
            log(f"  {len(out)}/{len(ids)} flights. {rate:.0f} flights/s")
    if since:
        dump()
    return out


def combine_ids(moments, ids):
    return st.combine(moments[i] for i in sorted(int(i) for i in ids))


# ------------------------------------------------------------------------------------------------ the files
def specs(store):
    """[(file name, kind, fold, train ids)] for every statistics file."""
    out = []
    for k in range(store.splits["n_dev_folds"]):
        tr, _ = ng.fold_split(store.splits, "dev", k)
        out.append((f"ngafid_fold{k}.json", "dev_fold", k, tr))
    for k in range(store.splits["n_dev_folds"]):
        tr, _ = ng.fold_split(store.splits, "random", k)
        out.append((f"ngafid_randfold{k}.json", "random_fold", k, tr))
    out.append(("ngafid_alldev.json", "alldev", None, sorted(int(i) for i in store.splits["dev"])))
    return out


def make_records(store, moments, source):
    recs = {}
    for name, kind, fold, tr in specs(store):
        if set(tr) & store.holdout:
            raise AssertionError("a HOLDOUT flight is in a TRAIN part")
        n, mean, m2 = combine_ids(moments, tr)
        mean, std = st.finalize(n, mean, m2)
        groups = sorted({store.meta(i).group_id for i in tr}) if kind != "random_fold" else None
        recs[name] = st.stats_record(
            kind=kind, fold=fold, channels=store.channels, n=n, mean=mean, std=std, flight_ids=tr, groups=groups, source=source
        )
    return recs


def two_pass_alldev(ids, cache_dir, n_channels):
    """A second method for the all-DEV file: pass 1 for the mean, pass 2 for the squared deviations. (n, mean, std)."""
    s = np.zeros(n_channels)
    n = np.zeros(n_channels, dtype=np.int64)
    for i in sorted(ids):
        x, _ = ng.read_cache_file(ng.cache_path(i, cache_dir))
        x = x.astype(np.float64)
        ok = np.isfinite(x)
        s += np.where(ok, x, 0.0).sum(axis=0)
        n += ok.sum(axis=0)
    mean = np.where(n > 0, s / np.maximum(n, 1), 0.0)
    q = np.zeros(n_channels)
    for i in sorted(ids):
        x, _ = ng.read_cache_file(ng.cache_path(i, cache_dir))
        x = x.astype(np.float64)
        ok = np.isfinite(x)
        d = np.where(ok, x - mean, 0.0)
        q += (d * d).sum(axis=0)
    std = np.where(n > 0, np.sqrt(q / np.maximum(n, 1)), 1.0)
    return n, mean, std


def write_guarded(path, rec, force):
    path = Path(path)
    new = json.dumps(rec, indent=1) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") == new:
            return "unchanged"
        if not force:
            raise Stop(f"{path} exists and differs from the new output. Nothing written. Use --force only if you intend to replace it.")
    st.write_json_atomic(path, rec)
    return "written"


def read_dataset_stats_csv(path):
    """The numeric columns of 2days/stats.csv as a float64 array (rows x columns), or None.

    For information only: nothing is taken from this file, so it must never stop a run. A cell that is not a number
    becomes NaN, a column with no number is left out, and a file that cannot be read gives None.
    """
    p = Path(path)
    if not p.is_file():
        return None
    try:
        import pandas as pd

        df = pd.read_csv(p)
        num = df.apply(pd.to_numeric, errors="coerce")
        keep = [c for c in df.columns if c != "i" and num[c].notna().any()]
        if not keep:
            return None
        return num[keep].to_numpy(dtype=np.float64)
    except Exception:  # any reading problem: this file is only shown, never used
        return None


def peek_dataset_stats_csv(path, n_lines=3, width=160):
    """The first lines of the file as text (each cut to `width` characters), or None. Shows what the file really is."""
    p = Path(path)
    if not p.is_file():
        return None
    try:
        with open(p, "r", encoding="utf-8", errors="replace") as f:
            lines = [f.readline().rstrip("\r\n") for _ in range(n_lines)]
    except OSError:
        return None
    return "\n".join("   " + (ln if len(ln) <= width else ln[:width] + " ...") for ln in lines if ln)


def run(
    *,
    cache_dir=None,
    manifest_path=None,
    header_path=None,
    splits_path=None,
    channels_path=None,
    out_dir=None,
    stats_csv=None,
    force=False,
    verify=True,
    log=say,
    checkpoint_every=500,
):
    cache_dir = Path(cache_dir or ng.CACHE_DIR)
    manifest_path = Path(manifest_path or ng.MANIFEST_JSON)
    header_path = Path(header_path or ng.HEADER_CSV)
    splits_path = Path(splits_path or ng.SPLITS_JSON)
    channels_path = Path(channels_path or ng.CHANNELS_YAML)
    out_dir = Path(out_dir or ng.STATS_DIR)

    store = ng.NgafidStore(cache_dir, header_path, splits_path, channels_path)
    manifest = check_manifest(manifest_path, store, header_path, splits_path, channels_path)
    dev = sorted(store.dev)
    assert not set(dev) & store.holdout
    log(f"{len(dev)} DEV flights. HOLDOUT ({len(store.holdout)} flights) is not opened.")
    moments = flight_moments_pass(dev, cache_dir, manifest, store.n_channels, cache_dir, log, checkpoint_every)

    source = {
        "cache_manifest_sha256": ng.sha256_file(manifest_path),
        "header_sha256": ng.sha256_file(header_path),
        "splits_sha256": ng.sha256_file(splits_path),
        "channels_yaml_sha256": ng.sha256_file(channels_path),
    }
    recs = make_records(store, moments, source)

    if verify:
        n2, mean2, std2 = two_pass_alldev(dev, cache_dir, store.n_channels)
        r = recs["ngafid_alldev.json"]
        a_mean, a_std = np.asarray(r["mean"]), np.asarray(r["std"])
        err = max(
            float(np.max(np.abs(mean2 - a_mean) / (np.abs(a_mean) + 1e-9))),
            float(np.max(np.abs(std2 - a_std) / (np.abs(a_std) + 1e-9))),
        )
        if not (n2.tolist() == r["n_valid"] and err < 1e-9):
            raise Stop(f"the two methods disagree on the all-DEV statistics (relative difference {err:.3g}). Nothing written.")
        log(f"check: two-pass recomputation of the all-DEV file agrees (relative difference {err:.2g}).")

    status = {name: write_guarded(out_dir / name, rec, force) for name, rec in recs.items()}
    return recs, status, store, (stats_csv and read_dataset_stats_csv(stats_csv))


def report(recs, status, store, csv_rows):
    a = recs["ngafid_alldev.json"]
    L = ["", "all-DEV statistics (raw channel units; units are assumed, see configs/channels_ngafid.yaml):"]
    L.append(f"   {'channel':10s} {'mean':>14s} {'std':>14s} {'n_valid':>12s}")
    for c, m, s, n in zip(a["channels"], a["mean"], a["std"], a["n_valid"]):
        L.append(f"   {c:10s} {m:14.4f} {s:14.4f} {n:12d}")
    L.append("")
    for name, s in status.items():
        r = recs[name]
        L.append(f"{name}: {s}   flights {r['n_flights']}   groups {r['train_groups']}")
    folds = [np.asarray(recs[f"ngafid_fold{k}.json"]["mean"]) for k in range(store.splits["n_dev_folds"])]
    spread = np.max(np.abs(np.stack(folds) - np.asarray(a["mean"])) / (np.asarray(a["std"]) + 1e-12), axis=0)
    L.append(f"largest difference between a fold mean and the all-DEV mean, in all-DEV std units: {spread.max():.3f} ({a['channels'][int(spread.argmax())]})")
    if csv_rows is not None:
        L.append("")
        L.append(f"data/raw/ngafid/2days/stats.csv has {csv_rows.shape[0]} rows x {csv_rows.shape[1]} columns. For information only:")
        for k in range(min(csv_rows.shape[0], 2)):
            row = csv_rows[k]
            L.append(f"   row {k} (first 6 values): {np.array2string(row[:6], precision=3)}")
        L.append(f"   all-DEV mean (first 6):     {np.array2string(np.asarray(a['mean'][:6]), precision=3)}")
        L.append(f"   all-DEV std (first 6):      {np.array2string(np.asarray(a['std'][:6]), precision=3)}")
    return L


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache-dir", default=str(ng.CACHE_DIR))
    ap.add_argument("--out-dir", default=str(ng.STATS_DIR))
    ap.add_argument("--force", action="store_true", help="replace existing statistics files that differ")
    ap.add_argument("--no-verify", action="store_true")
    a = ap.parse_args()
    try:
        recs, status, store, csv_rows = run(cache_dir=a.cache_dir, out_dir=a.out_dir, force=a.force, verify=not a.no_verify, stats_csv=ng.STATS_CSV)
    except (Stop, ValueError) as e:
        print(f"STOP: {e}", file=sys.stderr)
        sys.exit(2)
    say("\n".join(report(recs, status, store, csv_rows)))
    peek = peek_dataset_stats_csv(ng.STATS_CSV)
    if peek:
        say("\nfirst lines of data/raw/ngafid/2days/stats.csv (as they are in the file):\n" + peek)


if __name__ == "__main__":
    main()
