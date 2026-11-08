"""Synthetic N-CMAPSS files for the P5 N-CMAPSS tests: a model npz, a splits json and a TRAIN-statistics json in a temporary directory.
The real loader (data/ncmapss.py) and the real statistics check (data/datasets.ncmapss_stats) read them. Nothing here is real engine data."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from data import ncmapss as nc
from data import stats as st

W_NAMES = ["alt", "Mach", "TRA", "T2"]
XS_NAMES = ["T24", "T30", "T48", "T50", "P15", "P2", "P21", "P24", "Ps30", "P40", "P50", "Nf", "Nc", "Wf"]
# unit: (split, flight class, cycles)
UNITS = {2: ("train", 3, 10), 5: ("train", 3, 10), 18: ("train", 3, 9), 20: ("train", 3, 9), 10: ("val", 3, 10), 16: ("val", 3, 8),
         11: ("eval", 3, 8), 14: ("eval", 1, 8), 15: ("eval", 2, 8)}


def make_world(tmp_path, seed=0, downsample=10, w_names=None, xs_names=None, rows=(60, 120)):
    """Writes ds02-like files. Returns (store, stats_path). RUL falls by 1 per cycle; X_s drifts with the cycle, so a model can learn it."""
    rng = np.random.default_rng(seed)
    tmp_path = Path(tmp_path)
    cache = tmp_path / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    w_names, xs_names = list(w_names or W_NAMES), list(xs_names or XS_NAMES)
    sw, sx = len(w_names), len(xs_names)
    ws, xss, offs, unit, cycle, fc, hs, y, split, n_raw = [], [], [0], [], [], [], [], [], [], []
    for u in sorted(UNITS):
        sp, f, n_cyc = UNITS[u]
        for c in range(1, n_cyc + 1):
            raw = int(rng.integers(rows[0], rows[1] + 1))
            t = nc.n_blocks(raw, downsample)
            w = rng.normal(size=(t, sw)) * 0.5 + np.linspace(0, 1, t)[:, None]
            xs = rng.normal(size=(t, sx)) * 0.3
            xs[:, :3] += (c / n_cyc) * 2.0  # health signal: drifts up with the cycle
            ws.append(w.astype(np.float32))
            xss.append(xs.astype(np.float32))
            offs.append(offs[-1] + t)
            unit.append(u); cycle.append(c); fc.append(f); hs.append(1); y.append(n_cyc - c)
            split.append(nc.SPLIT_CODE[sp]); n_raw.append(raw)
    arrays = {
        "w": np.concatenate(ws), "x_s": np.concatenate(xss), "offsets": np.asarray(offs, dtype=np.int64), "unit": np.asarray(unit, dtype=np.int64),
        "cycle": np.asarray(cycle, dtype=np.int64), "fc": np.asarray(fc, dtype=np.int64), "hs": np.asarray(hs, dtype=np.int64),
        "y": np.asarray(y, dtype=np.int64), "split": np.asarray(split, dtype=np.int8), "n_raw": np.asarray(n_raw, dtype=np.int64),
        "w_names": np.asarray(w_names), "x_s_names": np.asarray(xs_names), "downsample": np.asarray(downsample),
    }
    np.savez(cache / "ds02_model.npz", **arrays)
    by = {s: sorted(u for u, v in UNITS.items() if v[0] == s) for s in ("train", "val", "eval")}
    splits = {"schema": "ncmapss_splits/1", "subset": "DS02", "file": "synthetic", "sha256": "0" * 64, "dev_units": sorted(by["train"] + by["val"]),
              "train_units": by["train"], "val_units": by["val"], "eval_units": by["eval"]}
    sp_path = tmp_path / "splits.json"
    sp_path.write_text(json.dumps(splits), encoding="utf-8")
    store = nc.NcmapssStore(cache_dir=cache, splits_path=sp_path)
    # TRAIN statistics, as data/stats.py makes them
    tr = store.indices("train")
    x = np.concatenate([np.concatenate([store.segment(int(i)).w, store.segment(int(i)).x_s], axis=1) for i in tr]).astype(np.float64)
    n, mean, m2 = st.flight_moments(x)
    std = np.sqrt(m2 / np.maximum(n, 1))
    rec = st.stats_record(kind="ncmapss_train", fold=None, channels=store.channels, n=n, mean=mean, std=std,
                          flight_ids=[store.key(int(i)) for i in tr], groups=by["train"], source="synthetic test data")
    stats_path = tmp_path / "ncmapss_train.json"
    st.write_json_atomic(stats_path, rec)
    return store, stats_path
