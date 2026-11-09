"""A small synthetic N-CMAPSS model file for the P6 tests. Real classes (data.ncmapss.NcmapssStore), made-up numbers. No real data."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from data import ncmapss as nc

# unit: (split, flight class, number of cycles)
UNITS = {2: ("train", 3, 6), 5: ("train", 3, 8), 10: ("val", 3, 5), 11: ("eval", 3, 4), 14: ("eval", 1, 5)}
X_S_OFFSET = 100.0  # the X_s values sit near 100, so a test can see whether an X_s value reached a model input


def make_store(root, seed=0, steps=(12, 30)):
    """Write splits.json and cache/ds02_model.npz under `root` and return (store, stats). stats = {"mean", "std"} of the TRAIN steps (18 channels)."""
    root = Path(root)
    rng = np.random.default_rng(seed)
    w_parts, xs_parts, offsets = [], [], [0]
    unit, cycle, fc, hs, y, split, n_raw = [], [], [], [], [], [], []
    for u, (sp, f, n_cyc) in UNITS.items():
        for c in range(1, n_cyc + 1):
            t = int(rng.integers(steps[0], steps[1] + 1))
            w_parts.append((rng.normal(size=(t, 4)) * np.array([5.0, 0.1, 10.0, 3.0]) + np.array([20.0, 0.5, 50.0, 280.0])).astype(np.float32))
            xs_parts.append((rng.normal(size=(t, 14)) + X_S_OFFSET).astype(np.float32))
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
    splits = {
        "subset": "DS02", "file": "synthetic.h5", "sha256": "0" * 64, "dev_units": [2, 5, 10], "train_units": [2, 5], "val_units": [10], "eval_units": [11, 14],
    }
    sp_path = root / "splits.json"
    sp_path.write_text(json.dumps(splits), encoding="utf-8")
    store = nc.NcmapssStore(cache_dir=cache, splits_path=sp_path)
    idx = store.indices("train")
    steps_x = np.concatenate([np.concatenate([store.segment(int(i)).w, store.segment(int(i)).x_s], axis=1) for i in idx]).astype(np.float64)
    stats = {"mean": steps_x.mean(axis=0), "std": steps_x.std(axis=0)}
    return store, stats
