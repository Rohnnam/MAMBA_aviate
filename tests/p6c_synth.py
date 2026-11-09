"""A synthetic N-CMAPSS world for the P6C tests: a raw HDF5 file (W, A, and a T array that must stay unread), the model file, the analysis file,
the splits file and the checksum list, with the layout of the real ones. Made-up numbers, no real data. h5py is needed for `write_raw`."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

# unit: (split, flight class, number of cycles). The cycle counts are those of DS02.
UNITS = {2: ("train", 3, 75), 5: ("train", 3, 89), 18: ("train", 3, 70), 20: ("train", 3, 67), 10: ("val", 3, 70), 16: ("val", 3, 75),
         11: ("eval", 3, 59), 14: ("eval", 1, 76), 15: ("eval", 2, 67)}  # fmt: skip
SPLIT_CODE = {"train": 0, "val": 1, "eval": 2}
THETA_NAMES = ["fan_eff_mod", "fan_flow_mod", "LPC_eff_mod", "LPC_flow_mod", "HPC_eff_mod", "HPC_flow_mod", "HPT_eff_mod", "HPT_flow_mod", "LPT_eff_mod", "LPT_flow_mod"]
VARYING = ["HPT_eff_mod", "LPT_eff_mod", "LPT_flow_mod"]
RAW_NAME = "data_set/N-CMAPSS_DS02-006.h5"


def make_world(root, seed=0, rows=(20, 36), raw=True, wsum=True):
    """Write the files under `root` (same layout as the repository) and return the facts a test needs.

    raw: write the HDF5 file and the checksum list (needs h5py). wsum: write the W-summary file directly from the made-up rows (not through the script).
    """
    root = Path(root)
    rng = np.random.default_rng(seed)
    a_rows = {"dev": [], "test": []}
    w_rows = {"dev": [], "test": []}
    unit, cycle, fc, split, n_raw = [], [], [], [], []
    theta_mean, wsum_rows = [], []
    for u, (sp, f, n_cyc) in UNITS.items():
        part = "test" if sp == "eval" else "dev"
        # the flights of unit 14 are shorter and a little different from the dev flights (as in the real data)
        shift = {14: (-0.3, 0.8), 15: (0.1, 1.1)}.get(u, (0.0, 1.0))
        for c in range(1, n_cyc + 1):
            t = int(rng.integers(rows[0], rows[1] + 1))
            alt = np.clip(rng.normal(20000 * (1 + shift[0]), 4000 * shift[1], t), 0, 35000)
            mach = np.clip(rng.normal(0.5 + 0.1 * shift[0], 0.05, t), 0.1, 0.9)
            tra = np.clip(rng.normal(60, 10, t), 0, 100)
            t2 = rng.normal(288 + 5 * shift[0], 3, t)
            w = np.column_stack([alt, mach, tra, t2])
            a = np.column_stack([np.full(t, u), np.full(t, c), np.full(t, f), np.ones(t)]).astype(np.float64)
            w_rows[part].append(w)
            a_rows[part].append(a)
            unit.append(u), cycle.append(c), fc.append(f), split.append(SPLIT_CODE[sp]), n_raw.append(t)
            wsum_rows.append([alt.mean(), alt.max(), mach.mean(), tra.mean(), t2.mean(), t2.max()])
            health = c / n_cyc
            th = np.zeros(10)
            th[6] = -0.05 * health + 0.002 * rng.standard_normal() + 1e-5 * (alt.mean() / 20000)
            th[8] = -0.04 * health ** 2 + 0.004 * rng.standard_normal() + 4e-4 * (t2.mean() - 288) / 3
            th[9] = -0.03 * health + 0.003 * rng.standard_normal() + 3e-4 * (mach.mean() - 0.5) / 0.05
            theta_mean.append(th)
    w_dev, w_test = (np.concatenate(w_rows[p]) for p in ("dev", "test"))
    a_dev, a_test = (np.concatenate(a_rows[p]) for p in ("dev", "test"))

    raw_path = root / "data" / "raw" / "ncmapss" / RAW_NAME
    if raw:
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        write_raw(raw_path, w_dev, a_dev, w_test, a_test, rng)
        sha = hashlib.sha256(raw_path.read_bytes()).hexdigest()
        (root / "data" / "raw" / "ncmapss.sha256").write_text(f"{sha} *{RAW_NAME}\n", encoding="utf-8")
    else:
        sha = "0" * 64

    cache = root / "data" / "cache" / "ncmapss"
    cache.mkdir(parents=True, exist_ok=True)
    unit, cycle, fc, split, n_raw = (np.array(v, dtype=np.int64) for v in (unit, cycle, fc, split, n_raw))
    s = len(unit)
    np.savez(cache / "ds02_model.npz", unit=unit, cycle=cycle, fc=fc, hs=np.ones(s, dtype=np.int64), y=np.zeros(s), split=split.astype(np.int8), n_raw=n_raw)
    steps = -(-n_raw // 10)
    offsets = np.concatenate([[0], np.cumsum(steps)]).astype(np.int64)
    np.savez(
        cache / "ds02_analysis.npz",
        theta=np.zeros((int(offsets[-1]), 10), dtype=np.float32), x_v=np.zeros((int(offsets[-1]), 14), dtype=np.float32),
        theta_cycle_mean=np.array(theta_mean, dtype=np.float64), offsets=offsets, unit=unit, cycle=cycle, split=split.astype(np.int8),
        downsample=np.array(10), theta_names=np.array(THETA_NAMES), x_v_names=np.array([f"xv{i}" for i in range(14)]),
    )  # fmt: skip
    splits = {
        "subset": "DS02", "file": RAW_NAME, "sha256": sha,
        "dev_units": sorted(u for u, v in UNITS.items() if v[0] != "eval"), "train_units": sorted(u for u, v in UNITS.items() if v[0] == "train"),
        "val_units": sorted(u for u, v in UNITS.items() if v[0] == "val"), "eval_units": sorted(u for u, v in UNITS.items() if v[0] == "eval"),
    }  # fmt: skip
    if wsum:
        np.savez(
            cache / "ds02_p6_wsummaries.npz", unit=unit, cycle=cycle, fc=fc, n_raw=n_raw, wsum=np.array(wsum_rows, dtype=np.float64),
            names=np.array(["alt_mean", "alt_max", "mach_mean", "tra_mean", "t2_mean", "t2_max"]), source_sha256=np.array(sha), source_file=np.array(RAW_NAME),
        )  # fmt: skip
    (root / "data" / "splits").mkdir(parents=True, exist_ok=True)
    (root / "data" / "splits" / "ncmapss_splits.json").write_text(json.dumps(splits), encoding="utf-8")
    return {
        "root": root, "cache": cache, "splits": root / "data" / "splits" / "ncmapss_splits.json", "raw": raw_path, "raw_sha": sha,
        "list": root / "data" / "raw" / "ncmapss.sha256", "unit": unit, "cycle": cycle, "fc": fc, "split": split, "n_raw": n_raw,
        "wsum": np.array(wsum_rows), "theta_cycle_mean": np.array(theta_mean), "w_dev": w_dev, "a_dev": a_dev, "w_test": w_test, "a_test": a_test,
    }  # fmt: skip


def write_raw(path, w_dev, a_dev, w_test, a_test, rng):
    import h5py

    with h5py.File(path, "w") as f:
        f.create_dataset("W_var", data=np.array([b"alt", b"Mach", b"TRA", b"T2"]))
        f.create_dataset("A_var", data=np.array([b"unit", b"cycle", b"Fc", b"hs"]))
        f.create_dataset("T_var", data=np.array([b"t0", b"t1"]))
        f.create_dataset("W_dev", data=w_dev)
        f.create_dataset("A_dev", data=a_dev)
        f.create_dataset("W_test", data=w_test)
        f.create_dataset("A_test", data=a_test)
        f.create_dataset("T_dev", data=np.full((len(a_dev), 2), np.nan))  # must never be read: NaN would stop a reader that looks
        f.create_dataset("T_test", data=np.full((len(a_test), 2), np.nan))
        f.create_dataset("X_s_dev", data=rng.standard_normal((len(a_dev), 2)))
