"""P2.7, P2.8, P2.9. The N-CMAPSS loader (model side).

The primary subset is the one in data/splits/ncmapss_splits.json (DS02, Table P1-B). The cache is made by
scripts/build_ncmapss_cache.py. This module reads the MODEL file only.

Files (in data/cache/ncmapss/, a symlink to a directory outside the repository)
    <subset>_model.npz       W, X_s, and the labels. Read by this module.                                P2.7, P2.8
    <subset>_analysis.npz    theta (T) and X_v. Written for the probe bench (P6). NOT read by this module.   P2.9
The analysis file has its own reader, data/ncmapss_analysis.py. This module never opens the analysis file and has no
path to it. That is how "the model loader does not read this file" (P2.9) and "model inputs do not contain theta or X_v"
(G2.7) are kept.

Segments (P2.8)
    One segment is one (unit, cycle) pair: the rows of one flight cycle of one engine, in file order.
    The model file keeps, for each segment: W (4 columns), X_s (14 columns), the label Y (RUL), and A = (unit, cycle, Fc, hs).
    Y, Fc, and hs must be constant inside a segment. The build stops if they are not.
    Segments are ordered by unit, then by cycle.

Downsampling (P2.7)
    Block mean with NCMAPSS_DOWNSAMPLE = 10 (configs/plan_constants.yaml), inside each segment.
    Block j holds rows 10 j to 10 j + 9. The last block of a segment holds the remaining rows and is the mean of those.
    So a segment of T rows gives ceil(T / 10) steps. (The PLAN does not say what happens to the remainder. This is the choice
    that loses no row.)

Splits
    TRAIN, VAL, and EVAL units come from data/splits/ncmapss_splits.json. `split` of a segment: 0 TRAIN, 1 VAL, 2 EVAL.
    R15: EVAL segments are for evaluation only. data/datasets.py refuses EVAL segments unless `eval_ok=True`.

Normalization
    z-score with the mean and the standard deviation of the TRAIN-unit steps (data/stats/ncmapss_train.json).
    There is no missing value in N-CMAPSS. The build stops if one is found.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from data.ngafid import npz_bytes_arrays, sha256_bytes, sha256_file, write_bytes_atomic  # noqa: F401  (re-used helpers)
from data.stats import STD_FLOOR

ROOT = Path(__file__).resolve().parents[1]

SPLITS_JSON = ROOT / "data" / "splits" / "ncmapss_splits.json"
CACHE_DIR = ROOT / "data" / "cache" / "ncmapss"
MANIFEST_JSON = ROOT / "data" / "cache" / "ncmapss.manifest.json"
STATS_JSON = ROOT / "data" / "stats" / "ncmapss_train.json"
RAW_DIR = ROOT / "data" / "raw" / "ncmapss"
CONSTANTS_YAML = ROOT / "configs" / "plan_constants.yaml"

MANIFEST_SCHEMA = "ncmapss_cache/1"
MAX_CYCLE = 1_000_000  # segment key = unit * MAX_CYCLE + cycle (the same key as scripts/inspect_ncmapss.py)
SPLIT_CODE = {"train": 0, "val": 1, "eval": 2}
SPLIT_NAME = {v: k for k, v in SPLIT_CODE.items()}
A_NAMES = ["unit", "cycle", "Fc", "hs"]
MODEL_KEYS = ("w", "x_s", "offsets", "unit", "cycle", "fc", "hs", "y", "split", "n_raw", "w_names", "x_s_names", "downsample")


def file_names(subset):
    s = str(subset).lower()
    return f"{s}_model.npz", f"{s}_analysis.npz"


def load_downsample(path=None) -> int:
    import yaml

    doc = yaml.safe_load(Path(path or CONSTANTS_YAML).read_text(encoding="utf-8"))
    return int(doc["training"]["NCMAPSS_DOWNSAMPLE"])


def load_splits(path=None) -> dict:
    d = json.loads(Path(path or SPLITS_JSON).read_text(encoding="utf-8"))
    for k in ("subset", "file", "sha256", "dev_units", "train_units", "val_units", "eval_units"):
        if k not in d:
            raise KeyError(f"{path or SPLITS_JSON}: no key {k!r}")
    tr, va, ev = set(d["train_units"]), set(d["val_units"]), set(d["eval_units"])
    if tr & va or tr & ev or va & ev:
        raise ValueError("TRAIN, VAL, and EVAL units are not disjoint")
    if tr | va != set(d["dev_units"]):
        raise ValueError("dev_units is not TRAIN plus VAL")
    return d


def split_of_unit(splits) -> dict:
    out = {}
    for name in ("train", "val", "eval"):
        for u in splits[f"{name}_units"]:
            out[int(u)] = SPLIT_CODE[name]
    return out


# ---------------------------------------------------------------------------------------------- segments and blocks
def segment_runs(unit, cycle):
    """Cut rows into runs of equal (unit, cycle). Return (starts, ends, unit_per_run, cycle_per_run).

    Raises ValueError if a (unit, cycle) pair is in two separate runs: the rows of a cycle must be together.
    """
    unit = np.asarray(unit, dtype=np.int64)
    cycle = np.asarray(cycle, dtype=np.int64)
    if unit.shape != cycle.shape or unit.ndim != 1:
        raise ValueError("unit and cycle must be 1-D arrays of the same length")
    if unit.size == 0:
        e = np.zeros(0, dtype=np.int64)
        return e, e.copy(), e.copy(), e.copy()
    if cycle.min() < 0 or cycle.max() >= MAX_CYCLE:
        raise ValueError("cycle numbers are outside 0 to 999999")
    change = np.flatnonzero((np.diff(unit) != 0) | (np.diff(cycle) != 0)) + 1
    starts = np.concatenate([[0], change]).astype(np.int64)
    ends = np.concatenate([change, [unit.size]]).astype(np.int64)
    key = unit[starts] * MAX_CYCLE + cycle[starts]
    if np.unique(key).size != key.size:
        raise ValueError("a (unit, cycle) pair is in two separate runs of rows")
    return starts, ends, unit[starts], cycle[starts]


def block_mean(x, factor):
    """Block mean along axis 0 with blocks of `factor` rows. The last block keeps the remaining rows. float64."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("x must be 2-D")
    f = int(factor)
    if f < 1:
        raise ValueError("factor must be at least 1")
    t = x.shape[0]
    if t == 0:
        return np.zeros((0, x.shape[1]))
    idx = np.arange(0, t, f)
    sums = np.add.reduceat(x, idx, axis=0)
    counts = np.diff(np.concatenate([idx, [t]])).astype(np.float64)
    return sums / counts[:, None]


def n_blocks(n_rows, factor):
    return -(-int(n_rows) // int(factor))


# ---------------------------------------------------------------------------------------------- normalization
def normalize(x, mean, std):
    """float32 z-score. std is floored at STD_FLOOR. No NaN is expected: N-CMAPSS has no missing value."""
    x = np.asarray(x, dtype=np.float32)
    mean32 = np.asarray(mean, dtype=np.float32)
    std32 = np.maximum(np.asarray(std, dtype=np.float64), STD_FLOOR).astype(np.float32)
    return ((x - mean32) / std32).astype(np.float32, copy=False)


# ---------------------------------------------------------------------------------------------- the model-side store
@dataclass
class NcSegment:
    w: np.ndarray  # (T, 4) float32, not normalized
    x_s: np.ndarray  # (T, 14) float32, not normalized
    y: float  # RUL label (raw)
    unit: int
    cycle: int
    fc: int
    hs: int
    split: int  # 0 TRAIN, 1 VAL, 2 EVAL
    n_raw: int  # rows before downsampling


class NcmapssStore:
    """The segments of the model file. All of it is held in memory (it is small)."""

    def __init__(self, cache_dir=None, splits_path=None):
        self.cache_dir = Path(cache_dir or CACHE_DIR)
        self.splits = load_splits(splits_path)
        model_name, _ = file_names(self.splits["subset"])
        path = self.cache_dir / model_name
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing. Run scripts/build_ncmapss_cache.py.")
        with np.load(path, allow_pickle=False) as z:
            missing = [k for k in MODEL_KEYS if k not in z.files]
            extra = [k for k in z.files if k not in MODEL_KEYS]
            if missing or extra:
                raise ValueError(f"{path}: missing arrays {missing}, unexpected arrays {extra}")
            self.arrays = {k: z[k] for k in MODEL_KEYS}
        a = self.arrays
        self.w_names = [str(v) for v in a["w_names"]]
        self.x_s_names = [str(v) for v in a["x_s_names"]]
        self.channels = self.w_names + self.x_s_names
        self.downsample = int(a["downsample"])
        self.offsets = a["offsets"]
        self.n_segments = int(a["unit"].shape[0])
        if self.offsets.shape != (self.n_segments + 1,) or self.offsets[0] != 0 or self.offsets[-1] != a["w"].shape[0]:
            raise ValueError(f"{path}: offsets do not match the arrays")
        if a["x_s"].shape[0] != a["w"].shape[0]:
            raise ValueError(f"{path}: w and x_s have different numbers of steps")

    def indices(self, split):
        """Segment indices of a split ('train', 'val', 'eval'), in segment order."""
        return np.flatnonzero(self.arrays["split"] == SPLIT_CODE[split])

    def units(self, split):
        return sorted({int(u) for u in self.arrays["unit"][self.indices(split)]})

    def key(self, i):
        return int(self.arrays["unit"][i]) * MAX_CYCLE + int(self.arrays["cycle"][i])

    def segment(self, i) -> NcSegment:
        a = self.arrays
        s, e = int(self.offsets[i]), int(self.offsets[i + 1])
        return NcSegment(
            w=a["w"][s:e],
            x_s=a["x_s"][s:e],
            y=float(a["y"][i]),
            unit=int(a["unit"][i]),
            cycle=int(a["cycle"][i]),
            fc=int(a["fc"][i]),
            hs=int(a["hs"][i]),
            split=int(a["split"][i]),
            n_raw=int(a["n_raw"][i]),
        )
