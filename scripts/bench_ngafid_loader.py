"""R2.1. Loader throughput (flights per second) of the NGAFID batches.

    python scripts/bench_ngafid_loader.py [--n 300] [--batch-size 8] [--workers 0,2,4] [--repeats 3] [--out docs/results/R2_1_loader.json]

What is timed: a DataLoader over N flights of the TRAIN part of DEV fold 0 (cache read, forward fill, z-score, phase machine,
padding, tensors). The flights are chosen with numpy.random.default_rng(0). No HOLDOUT flight is read.
The loader runs in order (no shuffle), so every pass reads the same flights.

The headline value of R2.1 is: num_workers = 0, the median flights per second of the repeats.
The other worker counts and the split of the time by step (single process) are reported next to it.
The first pass of the first setting may read from a cold disk cache. All passes are listed.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data import datasets as ds  # noqa: E402
from data import ngafid as ng  # noqa: E402
from data.phases import segment_phases  # noqa: E402


class Stop(Exception):
    pass


def say(msg):
    print(msg, flush=True)


def choose(ids, n, seed=0):
    ids = sorted(int(i) for i in ids)
    n = min(int(n), len(ids))
    return [int(i) for i in np.random.default_rng(seed).choice(np.array(ids), size=n, replace=False)]


def time_pass(loader):
    t0 = time.perf_counter()
    n = 0
    for b in loader:
        n += int(b["x"].shape[0])
    return n, time.perf_counter() - t0


def step_split(dataset, ids):
    """Seconds spent in each step, one process, same flights. Each step is timed over all flights."""
    store = dataset.store
    t_read = t_prep = t_phase = 0.0
    rows = 0
    nbytes = 0
    for mi in ids:
        t0 = time.perf_counter()
        fl = store.load(mi)
        t1 = time.perf_counter()
        ng.prepare_input(fl.x, dataset.mean, dataset.std)
        t2 = time.perf_counter()
        cols = [np.where(fl.nan_mask[:, c], np.nan, fl.x[:, c]) for c in dataset.phase_cols]
        segment_phases(*cols, dataset.phase_config)
        t3 = time.perf_counter()
        t_read += t1 - t0
        t_prep += t2 - t1
        t_phase += t3 - t2
        rows += fl.x.shape[0]
        nbytes += fl.x.nbytes
    total = t_read + t_prep + t_phase
    return {
        "seconds": {"cache_read": t_read, "fill_and_zscore": t_prep, "phases": t_phase, "total": total},
        "share": {"cache_read": t_read / total, "fill_and_zscore": t_prep / total, "phases": t_phase / total},
        "flights": len(ids),
        "rows": rows,
        "array_bytes": nbytes,
    }


def run(*, n=300, batch_size=8, workers=(0, 2, 4), repeats=3, cache_dir=None, header_path=None, splits_path=None, channels_path=None, stats_dir=None, log=say):
    store = ng.NgafidStore(cache_dir, header_path, splits_path, channels_path)
    train, _ = ds.fold_datasets(store, "dev", 0, stats_dir)
    ids = choose(train.ids, n)
    if set(ids) & store.holdout:
        raise Stop("a HOLDOUT flight was chosen")
    dataset = ds.NgafidDataset(store, ids, train.mean, train.std, train.phase_config)
    if 0 not in workers:
        raise Stop("workers must include 0 (the headline value)")
    log(f"{len(ids)} flights of the TRAIN part of DEV fold 0. Batch size {batch_size}. Repeats {repeats}.")
    result = {"schema": "ngafid_loader_throughput/1", "n_flights": len(ids), "batch_size": int(batch_size), "repeats": int(repeats), "by_workers": {}}
    for w in workers:
        passes = []
        for r in range(repeats):
            loader = ds.make_loader(dataset, batch_size, num_workers=w)
            count, secs = time_pass(loader)
            if count != len(ids):
                raise Stop(f"the loader gave {count} flights, expected {len(ids)}")
            passes.append(count / secs)
            log(f"workers {w}  pass {r + 1}: {count / secs:8.1f} flights/s  ({secs:.2f} s)")
        result["by_workers"][str(w)] = {"flights_per_s": passes, "median": statistics.median(passes)}
    result["headline_flights_per_s"] = result["by_workers"]["0"]["median"]
    result["headline_definition"] = "num_workers 0, median of the repeats"
    result["step_split"] = step_split(dataset, ids)
    result["machine"] = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": __import__("torch").__version__,
        "cpu_count": os.cpu_count(),
        "platform": platform.platform(),
    }
    sp = result["step_split"]["share"]
    log(f"time by step (one process): cache read {100 * sp['cache_read']:.0f} %, fill and z-score {100 * sp['fill_and_zscore']:.0f} %, phases {100 * sp['phases']:.0f} %")
    log(f"R2.1 headline: {result['headline_flights_per_s']:.1f} flights/s (num_workers 0)")
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--workers", default="0,2,4")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default=None, help="write the result as JSON")
    a = ap.parse_args()
    try:
        res = run(n=a.n, batch_size=a.batch_size, workers=tuple(int(v) for v in a.workers.split(",")), repeats=a.repeats)
    except (Stop, ValueError, KeyError, FileNotFoundError) as e:
        print(f"STOP: {e}", file=sys.stderr)
        sys.exit(2)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
        say(f"{a.out}: written")


if __name__ == "__main__":
    main()
