"""Made-up inputs for the P7 tests. Real classes (data.ncmapss.NcmapssStore, audit.targets), made-up numbers. No real data.

make_store2     a model file with more cycles than tests/p6_synth.py (6 dev units, 2 EVAL units), splits file consistent with it
make_wsum       the W-summary file of P6C for that store (summaries computed from the made-up W) and its manifest
make_reps       a representation file runs/P6_reps/FstarN_ds02_s0.npz whose R is a noisy linear function of the W summaries, and its manifest
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from data import ncmapss as nc

# unit: (split, flight class, number of cycles)
UNITS2 = {2: ("train", 3, 26), 5: ("train", 3, 26), 10: ("val", 3, 22), 16: ("val", 3, 22), 18: ("train", 3, 24), 20: ("train", 3, 24), 11: ("eval", 3, 12), 14: ("eval", 1, 14)}
W_NAMES = ["alt_mean", "alt_max", "mach_mean", "tra_mean", "t2_mean", "t2_max"]


def make_store2(root, seed=0, steps=(10, 24), units=None):
    root = Path(root)
    units = units or UNITS2
    rng = np.random.default_rng(seed)
    w_parts, xs_parts, offsets = [], [], [0]
    unit, cycle, fc, hs, y, split, n_raw = [], [], [], [], [], [], []
    for u, (sp, f, n_cyc) in sorted(units.items()):  # the real model file is ordered by unit, then cycle
        base = rng.normal(size=4) * np.array([2.0, 0.05, 4.0, 1.0])  # a flight profile per unit, so that the summaries differ between units
        for c in range(1, n_cyc + 1):
            t = int(rng.integers(steps[0], steps[1] + 1))
            level = rng.normal(size=4) * np.array([3.0, 0.08, 6.0, 2.0])  # and per cycle
            w_parts.append((rng.normal(size=(t, 4)) * np.array([5.0, 0.1, 10.0, 3.0]) + np.array([20.0, 0.5, 50.0, 280.0]) + base + level).astype(np.float32))
            xs_parts.append((rng.normal(size=(t, 14)) + 100.0 + np.linspace(0, 2, t)[:, None]).astype(np.float32))
            offsets.append(offsets[-1] + t)
            unit.append(u), cycle.append(c), fc.append(f), hs.append(1), y.append(float(n_cyc - c)), split.append(nc.SPLIT_CODE[sp]), n_raw.append(t * 10)
    arrays = {
        "w": np.concatenate(w_parts), "x_s": np.concatenate(xs_parts), "offsets": np.array(offsets, dtype=np.int64),
        "unit": np.array(unit, dtype=np.int64), "cycle": np.array(cycle, dtype=np.int64), "fc": np.array(fc, dtype=np.int64), "hs": np.array(hs, dtype=np.int64),
        "y": np.array(y, dtype=np.float64), "split": np.array(split, dtype=np.int8), "n_raw": np.array(n_raw, dtype=np.int64),
        "w_names": np.array(["alt", "Mach", "TRA", "T2"]),
        "x_s_names": np.array(["T24", "T30", "T48", "T50", "P15", "P2", "P21", "P24", "Ps30", "P40", "P50", "Nf", "Nc", "Wf"]),
        "downsample": np.array(10),
    }
    cache = root / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    np.savez(cache / "ds02_model.npz", **arrays)
    by = lambda s: sorted(u for u, v in units.items() if v[0] == s)  # noqa: E731
    splits = {
        "subset": "DS02", "file": "synthetic.h5", "sha256": "0" * 64, "dev_units": sorted(by("train") + by("val")), "train_units": by("train"), "val_units": by("val"),
        "eval_units": by("eval"),
    }
    sp_path = root / "splits.json"
    sp_path.write_text(json.dumps(splits), encoding="utf-8")
    store = nc.NcmapssStore(cache_dir=cache, splits_path=sp_path)
    idx = store.indices("train")
    steps_x = np.concatenate([np.concatenate([store.segment(int(i)).w, store.segment(int(i)).x_s], axis=1) for i in idx]).astype(np.float64)
    stats = {"mean": steps_x.mean(axis=0), "std": steps_x.std(axis=0)}
    return store, stats


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def w_summaries_of(store):
    """(n_segments, 6): alt_mean, alt_max, mach_mean, tra_mean, t2_mean, t2_max from the (made-up) W of each segment."""
    rows = []
    for i in range(store.n_segments):
        w = store.segment(i).w.astype(np.float64)
        rows.append([w[:, 0].mean(), w[:, 0].max(), w[:, 1].mean(), w[:, 2].mean(), w[:, 3].mean(), w[:, 3].max()])
    return np.array(rows)


def make_wsum(store, root, with_manifest=True):
    """Write cache/ds02_p6_wsummaries.npz (the keys of audit.targets.WSUM_KEYS) and docs/results/P6_inputs.sha256 under `root`. Returns (wsum (n, 6), file path, manifest path)."""
    root = Path(root)
    wsum = w_summaries_of(store)
    a = store.arrays
    path = Path(store.cache_dir) / "ds02_p6_wsummaries.npz"
    np.savez(path, unit=a["unit"], cycle=a["cycle"], fc=a["fc"], n_raw=a["n_raw"], wsum=wsum, names=np.array(W_NAMES), source_sha256=np.array("0" * 64), source_file=np.array("synthetic.h5"))
    manifest = root / "docs" / "results" / "P6_inputs.sha256"
    if with_manifest:
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(f"{sha256_file(path)}  data/cache/ncmapss/{path.name}\n", encoding="utf-8")
    return wsum, path, manifest


def make_reps(store, wsum, root, seed=0, d=64, noise=0.3, model_id="FstarN_ds02_s0"):
    """runs/P6_reps/<model_id>.npz under `root` with unit, cycle, fc, split, R (d columns) and docs/results/P6_representations.sha256. R = z(W summaries) @ M + noise.
    Returns (R, file path, manifest path)."""
    root = Path(root)
    rng = np.random.default_rng(seed)
    z = (wsum - wsum.mean(axis=0)) / wsum.std(axis=0)
    r = z @ rng.normal(size=(wsum.shape[1], d)) + noise * rng.normal(size=(wsum.shape[0], d))
    a = store.arrays
    path = root / "runs" / "P6_reps" / f"{model_id}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, unit=a["unit"], cycle=a["cycle"], fc=a["fc"], split=a["split"], y=a["y"], R=r.astype(np.float32), rul=a["y"].astype(np.float32))
    manifest = root / "docs" / "results" / "P6_representations.sha256"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(f"{sha256_file(path)}  runs/P6_reps/{path.name}\n", encoding="utf-8")
    return r.astype(np.float32), path, manifest
