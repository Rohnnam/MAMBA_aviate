"""A small fake N-CMAPSS world for the P2 tests. It has the layout of the real DS02 file.

    <root>/data/raw/ncmapss/data_set/N-CMAPSS_DS02-006.h5   A_dev, W_dev, X_s_dev, X_v_dev, T_dev, Y_dev, the same for _test, and *_var
    <root>/data/splits/ncmapss_splits.json                   the units of the real split (TRAIN 2 5 18 20, VAL 10 16, EVAL 11 14 15)
    <root>/configs/plan_constants.yaml                       copy of the repository file (NCMAPSS_DOWNSAMPLE = 10)
    <root>/data/cache/ncmapss                                empty

Inside a cycle Y, Fc, hs, and theta are constant. The row counts of the cycles include 1, 9, 10, 11, 20, and 23 rows,
so the block rule (the last block holds the remaining rows) is exercised.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np

REPO = Path(__file__).resolve().parents[1]
T_VAR = ["fan_eff_mod", "fan_flow_mod", "LPC_eff_mod", "LPC_flow_mod", "HPC_eff_mod", "HPC_flow_mod",
         "HPT_eff_mod", "HPT_flow_mod", "LPT_eff_mod", "LPT_flow_mod"]  # fmt: skip
W_VAR = ["alt", "Mach", "TRA", "T2"]
XS_VAR = ["T24", "T30", "T48", "T50", "P15", "P2", "P21", "P24", "Ps30", "P40", "P50", "Nf", "Nc", "Wf"]
XV_VAR = ["T40", "P30", "P45", "W21", "W22", "W25", "W31", "W32", "W48", "W50", "SmFan", "SmLPC", "SmHPC", "phi"]
ROW_CHOICES = [1, 9, 10, 11, 20, 23, 30, 34, 7]


@dataclass
class NcWorld:
    root: Path
    h5_path: Path
    splits_path: Path
    constants_path: Path
    cache_dir: Path
    manifest_path: Path
    stats_path: Path
    splits: dict
    truth: dict = field(default_factory=dict)  # (unit, cycle) -> dict of raw float64 arrays and scalars
    n_unique: int = 0


def _make_part(rng, order, cycles_of, truth, layout):
    """The arrays of one part. `layout` decides the order of the (unit, cycle) chunks in the file:
    "unit_major"      unit by unit, cycles in order (the real layout)
    "cycle_major"     cycle 1 of every unit, then cycle 2 of every unit, ... (units interleaved)
    "shuffled_cycles" unit by unit, the cycles of a unit in random order
    The rows inside a chunk are always in time order.
    """
    chunks = []
    for u in order:
        n_cyc = cycles_of[u]
        fc = {2: 3, 5: 3, 10: 3, 16: 3, 18: 3, 20: 3, 11: 1, 14: 2, 15: 3}.get(u, 1)
        for c in range(1, n_cyc + 1):
            n = int(rng.choice(ROW_CHOICES))
            hs = 1 if c <= 0.6 * n_cyc else 0
            y = float(n_cyc - c)
            theta = rng.normal(size=10) * 0.01
            w = rng.normal(size=(n, 4)) * [1000, 0.1, 5, 10] + [20000, 0.5, 60, 500]
            xs = rng.normal(size=(n, 14)) * np.arange(1, 15) + 100.0 * np.arange(14)
            xv = rng.normal(size=(n, 14))
            truth[(u, c)] = dict(w=w, x_s=xs, x_v=xv, theta=np.tile(theta, (n, 1)), y=y, fc=fc, hs=hs, n=n)
            chunks.append((u, c))
    if layout == "cycle_major":
        chunks.sort(key=lambda k: (k[1], order.index(k[0])))
    elif layout == "shuffled_cycles":
        idx = rng.permutation(len(chunks))
        chunks = [chunks[i] for i in idx]
        chunks.sort(key=lambda k: order.index(k[0]))  # stable: units stay together, cycles keep the random order
    rows = {k: [] for k in ("A", "W", "X_s", "X_v", "T", "Y")}
    for u, c in chunks:
        t = truth[(u, c)]
        n = t["n"]
        rows["A"].append(np.tile([u, c, t["fc"], t["hs"]], (n, 1)).astype(np.float64))
        rows["W"].append(t["w"])
        rows["X_s"].append(t["x_s"])
        rows["X_v"].append(t["x_v"])
        rows["T"].append(t["theta"])
        rows["Y"].append(np.full((n, 1), t["y"]))
    return {k: np.concatenate(v) for k, v in rows.items()}


def make_nc_world(root, seed=0, shuffle_units=False, layout="unit_major", dev_units=(2, 5, 10, 16, 18, 20), eval_units=(11, 14, 15)):
    root = Path(root)
    rng = np.random.default_rng(seed)
    h5 = root / "data/raw/ncmapss/data_set/N-CMAPSS_DS02-006.h5"
    h5.parent.mkdir(parents=True, exist_ok=True)
    (root / "data/splits").mkdir(parents=True, exist_ok=True)
    (root / "configs").mkdir(parents=True, exist_ok=True)
    cache = root / "data/cache/ncmapss"
    cache.mkdir(parents=True, exist_ok=True)
    (root / "configs/plan_constants.yaml").write_text((REPO / "configs/plan_constants.yaml").read_text(encoding="utf-8"), encoding="utf-8")

    truth = {}
    cycles_of = {u: int(rng.integers(3, 8)) for u in list(dev_units) + list(eval_units)}
    d_order = list(dev_units)
    t_order = list(eval_units)
    if shuffle_units:
        rng.shuffle(d_order)
        rng.shuffle(t_order)
    dev = _make_part(rng, d_order, cycles_of, truth, layout)
    test = _make_part(rng, t_order, cycles_of, truth, layout)
    with h5py.File(h5, "w") as f:
        for part, d in (("dev", dev), ("test", test)):
            for k, v in d.items():
                f.create_dataset(f"{k}_{part}", data=v)
        for k, names in (("A", ["unit", "cycle", "Fc", "hs"]), ("T", T_VAR), ("W", W_VAR), ("X_s", XS_VAR), ("X_v", XV_VAR)):
            f.create_dataset(f"{k}_var", data=np.array([v.encode() for v in names]))
    sha = hashlib.sha256(h5.read_bytes()).hexdigest()
    val = [10, 16] if 10 in dev_units and 16 in dev_units else list(dev_units)[:1]
    train = [u for u in dev_units if u not in val]
    splits = {
        "schema": "ncmapss_splits/1",
        "subset": "DS02",
        "file": "data_set/N-CMAPSS_DS02-006.h5",
        "sha256": sha,
        "dev_units": sorted(dev_units),
        "train_units": sorted(train),
        "val_units": sorted(val),
        "eval_units": sorted(eval_units),
    }
    sp = root / "data/splits/ncmapss_splits.json"
    sp.write_text(json.dumps(splits), encoding="utf-8")
    return NcWorld(
        root=root, h5_path=h5, splits_path=sp, constants_path=root / "configs/plan_constants.yaml", cache_dir=cache,
        manifest_path=root / "data/cache/ncmapss.manifest.json", stats_path=root / "data/stats/ncmapss_train.json",
        splits=splits, truth=truth, n_unique=len(truth),
    )
