"""P8.4, P8.5. The per-flight table and the DTW cost tables, built once from the flight cache and reused.

    python -m audit.p8_prep table            # all 9156 DEV flights: five summaries, 256-point profile, sigmas
    python -m audit.p8_prep dtw --fold 0     # DTW costs between the before-flights and the after-flights of the VAL part of DEV fold 0

table  -> runs/P8_cache/flight_table_dev.npz   ids, alt_mean, ias_mean, oat_mean, duration, vspd_std, profile float32 (n, 256, 2), ok_profile
          docs/results/P8_flight_table.json    counts, sigma_OAT, sigma_duration, hashes (record)
dtw    -> runs/P8_cache/dtw_dev<k>.npz         dtw float64 (n_before, n_after), before_ids, after_ids, n_points
About 7 to 14 minutes per fold (1.3 million pairs; DEC-59 (c)). A flight without a profile is left out of the table of pairs.
HOLDOUT flights are never read: the ids come from the DEV list and the VAL parts of DEV folds, and `assert_no_holdout` runs on them.
Nothing here uses a model.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from audit import matched_pairs as mp
from audit import p8_constants as pc
from audit import p8_flights as pf

SCHEMA = "p8_flight_table/1"
TABLE_NPZ = "flight_table_dev.npz"


def sha256_array(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def write_json_atomic(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def save_npz_atomic(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def table_record(table, sig, n_points):
    """The record of the flight table (pure function of the table)."""
    ok = np.asarray(table["ok_profile"], dtype=bool)
    summ = {}
    for k in pf.SUMMARY_NAMES:
        v = np.asarray(table[k], dtype=np.float64)
        f = v[np.isfinite(v)]
        summ[k] = {
            "n_nan": int((~np.isfinite(v)).sum()),
            "mean": float(f.mean()) if f.size else None, "std": float(f.std()) if f.size else None,
            "min": float(f.min()) if f.size else None, "median": float(np.median(f)) if f.size else None, "max": float(f.max()) if f.size else None,
        }
    return {
        "schema": SCHEMA, "task": "P8.4", "n_flights": int(len(table["ids"])), "n_points": int(n_points),
        "n_with_profile": int(ok.sum()), "n_without_profile": int((~ok).sum()), "sigma_oat": sig["sigma_oat"], "sigma_duration": sig["sigma_duration"],
        "summaries": summ, "sha256_ids": sha256_array(np.asarray(table["ids"], dtype=np.int64)), "sha256_profile": sha256_array(table["profile"]),
    }


def build_table_cmd(root, out_dir, record_path, log=print):
    from data import ngafid as ng
    from data import stats as st
    from train.checks import assert_no_holdout

    store = ng.NgafidStore()
    ids = sorted(int(i) for i in store.dev)
    assert_no_holdout(ids, store)
    c = pc.constants()
    n_points = int(c["DTW_POINTS"])
    s = st.read_stats(ng.STATS_DIR / "ngafid_alldev.json")
    if s["channels"] != store.channels:
        raise ValueError("the all-DEV statistics file has other channels than the channel file")
    if s["train_flight_ids"] != ids:
        raise ValueError("the all-DEV statistics file does not list exactly the DEV flights")
    cols = {n: store.channels.index(n) for n in pf.NEEDED}
    mean = {n: float(s["mean"][cols[n]]) for n in pf.NEEDED}
    std = {n: float(s["std"][cols[n]]) for n in pf.NEEDED}

    def load_raw(mi):
        fl = store.load(mi)
        return np.where(fl.nan_mask, np.nan, fl.x)

    out = Path(root) / out_dir / TABLE_NPZ
    if out.is_file():
        log(f"{out} exists. Not built again; the record is made again from it.")
        table = load_table(root, out_dir)
        if table["ids"].tolist() != ids:
            raise ValueError(f"{out} does not hold exactly the DEV flights. Remove it by hand and run again.")
    else:
        t0 = time.time()
        table = pf.build_table(ids, load_raw, cols, n_points, mean, std, progress=lambda d, n: log(f"  table: {d}/{n} ({time.time() - t0:.0f} s)"))
        save_npz_atomic(out, **table)
    sig = pf.sigmas(table["duration"], std["OAT"])
    rec = table_record(table, sig, n_points)
    rec["file"] = str(Path(out_dir) / TABLE_NPZ)
    write_json_atomic(Path(root) / record_path, rec)
    log(f"table: {out}  {rec['n_with_profile']}/{rec['n_flights']} flights with a profile; sigma_OAT {sig['sigma_oat']:.4f}, sigma_duration {sig['sigma_duration']:.1f}")
    return rec


def load_table(root, out_dir):
    f = np.load(Path(root) / out_dir / TABLE_NPZ)
    return {k: f[k] for k in f.files}


def split_before_after(table, val_ids, before_flag):
    """Rows of the table for the VAL flights with a profile, split by label. before_flag(mi) -> 1 before, 0 after.
    Returns (before_rows, after_rows, before_ids, after_ids)."""
    pos = {int(m): r for r, m in enumerate(table["ids"])}
    rows = [(int(mi), pos[int(mi)]) for mi in val_ids if table["ok_profile"][pos[int(mi)]]]
    b = [(mi, r) for mi, r in rows if before_flag(mi) == 1]
    a = [(mi, r) for mi, r in rows if before_flag(mi) == 0]
    return (np.array([r for _, r in b], dtype=np.int64), np.array([r for _, r in a], dtype=np.int64),
            np.array([mi for mi, _ in b], dtype=np.int64), np.array([mi for mi, _ in a], dtype=np.int64))


def dtw_cmd(root, out_dir, fold, log=print):
    from data import ngafid as ng
    from train.checks import assert_no_holdout

    store = ng.NgafidStore()
    _, val = ng.fold_split(store.splits, "dev", fold)
    assert_no_holdout(val, store)
    out = Path(root) / out_dir / f"dtw_dev{fold}.npz"
    if out.is_file():
        log(f"{out} exists. Not computed again.")
        return out
    table = load_table(root, out_dir)
    n_points = int(pc.constants()["DTW_POINTS"])
    rb, ra, ib, ia = split_before_after(table, val, lambda mi: store.meta(mi).before_after)
    log(f"fold {fold}: {rb.size} before-flights x {ra.size} after-flights = {rb.size * ra.size} pairs")
    t0 = time.time()
    last = [0]

    def prog(d, n):
        if d - last[0] >= 100000 or d == n:
            last[0] = d
            log(f"  dtw fold {fold}: {d}/{n} ({time.time() - t0:.0f} s)")

    dtw = mp.dtw_table(table["profile"][rb], table["profile"][ra], progress=prog)
    save_npz_atomic(out, dtw=dtw, before_ids=ib, after_ids=ia, n_points=np.int64(n_points))
    log(f"dtw: {out}  ({time.time() - t0:.0f} s)")
    return out


def main(argv=None):
    from utils.runlog import REPO_ROOT

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=["table", "dtw"])
    ap.add_argument("--fold", type=int, default=None)
    ap.add_argument("--root", default=str(REPO_ROOT))
    ap.add_argument("--out", default="runs/P8_cache")
    ap.add_argument("--record", default="docs/results/P8_flight_table.json")
    args = ap.parse_args(argv)
    log = lambda s: print(s, flush=True)  # noqa: E731
    if args.what == "table":
        build_table_cmd(args.root, args.out, args.record, log)
    else:
        if args.fold is None:
            ap.error("dtw needs --fold")
        dtw_cmd(args.root, args.out, args.fold, log)
    return 0


if __name__ == "__main__":
    sys.exit(main())
