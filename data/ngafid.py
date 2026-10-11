"""P2.1, P2.2, P2.6. The NGAFID flight loader and the flight cache.

What one flight is
    x         float32 array (T, C). C = 23 channels in the order of configs/channels_ngafid.yaml. A missing value is NaN.
    nan_mask  bool array (T, C). True where x is not finite (NaN, null, or inf).
    meta      FlightMeta: label, class, group key, length, and the other header fields.

Where the flights come from
    The parquet parts in data/raw/ngafid/all_flights/one_parq/ hold the sensor rows. Columns: the 23 channels,
    `timestep`, `cluster`, and `Master Index`. `cluster` and `timestep` are never model inputs.
    The header data/raw/ngafid/2days/flight_header.csv holds the labels and the predefined fold of each benchmark flight.
    scripts/build_ngafid_cache.py reads each benchmark flight once and writes data/cache/ngafid/<master_index>.npz.
    Every later reader uses the cache. `load_flight` does not fall back to parquet.

Rows of one flight
    Rows are sorted by `timestep` (stable). Whether `timestep` is contiguous is recorded in the manifest. The loader
    does not repair gaps. A row is one time step.

R14 (HOLDOUT)
    The build script copies HOLDOUT flights into the cache without any analysis of their sensor values.
    It records rows, bytes, checksum, and the structure of `timestep` for them. It computes no sensor statistics for them.
    data/datasets.py refuses to build a dataset over a HOLDOUT flight unless `holdout_ok=True`.

P2.2 (model input)
    prepare_input(x, mean, std):
      1. A value that is not finite is missing. The mask records it.
      2. Causal forward fill: a missing value takes the last non-missing value of the same channel.
      3. z-score with the TRAIN statistics: (x - mean) / max(std, STD_FLOOR), in float32.
      4. A value that is still missing (no earlier value in that channel) becomes 0, the mean in z-score units.
    The same function runs in training and in serving. It uses no future row.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from data.stats import STD_FLOOR

ROOT = Path(__file__).resolve().parents[1]

CHANNELS_YAML = ROOT / "configs" / "channels_ngafid.yaml"
SPLITS_JSON = ROOT / "data" / "splits" / "ngafid_splits.json"
HEADER_CSV = ROOT / "data" / "raw" / "ngafid" / "2days" / "flight_header.csv"
STATS_CSV = ROOT / "data" / "raw" / "ngafid" / "2days" / "stats.csv"
PARQUET_DIR = ROOT / "data" / "raw" / "ngafid" / "all_flights" / "one_parq"
CACHE_DIR = ROOT / "data" / "cache" / "ngafid"
MANIFEST_JSON = ROOT / "data" / "cache" / "ngafid.manifest.json"
STATS_DIR = ROOT / "data" / "stats"

ID_COL = "Master Index"
TS_COL = "timestep"
MANIFEST_SCHEMA = "ngafid_cache/1"
CACHE_FORMAT = "npz, stored. arrays: x float32 (T, C), timestep int64 (T,)"
FOLD_KINDS = {"dev": "dev_folds", "random": "random_folds"}
GROUP_KEY = "predefined"


# ---------------------------------------------------------------------------------------------- small helpers
def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path, chunk=1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def natural_key(p):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", Path(p).name)]


def write_bytes_atomic(path, data: bytes):
    """Write, flush to disk, then rename. A reader sees the old file or the whole new file, never a part."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


# ---------------------------------------------------------------------------------------------- channels
def load_channels(path=None):
    """(names, groups). `names` is the model input order. `groups` maps a group name to a list of channel indices."""
    import yaml

    cfg = yaml.safe_load(Path(path or CHANNELS_YAML).read_text(encoding="utf-8"))
    names = [c["name"] for c in cfg["channels"]]
    if len(set(names)) != len(names):
        raise ValueError("duplicate channel name in the channel file")
    groups: dict[str, list[int]] = {}
    for i, c in enumerate(cfg["channels"]):
        groups.setdefault(c["group"], []).append(i)
    return names, groups


# ---------------------------------------------------------------------------------------------- splits and header
def load_splits(path=None):
    return json.loads(Path(path or SPLITS_JSON).read_text(encoding="utf-8"))


def fold_split(splits, kind, k):
    """(train_ids, val_ids), both sorted. `kind` is 'dev' (predefined folds) or 'random'. TRAIN = DEV minus the VAL part."""
    if kind not in FOLD_KINDS:
        raise ValueError(f"kind must be one of {sorted(FOLD_KINDS)}")
    parts = splits[FOLD_KINDS[kind]]
    if str(k) not in parts:
        raise KeyError(f"no {kind} fold {k}. Folds: {sorted(parts)}")
    val = sorted(int(i) for i in parts[str(k)])
    val_set = set(val)
    train = sorted(int(i) for i in splits["dev"] if int(i) not in val_set)
    hold = set(int(i) for i in splits["holdout"])
    if hold & (val_set | set(train)):
        raise AssertionError("a HOLDOUT flight is in a DEV fold")
    return train, val


def benchmark_ids(splits):
    """All benchmark flights: DEV then HOLDOUT, sorted."""
    return sorted(int(i) for i in list(splits["dev"]) + list(splits["holdout"]))


@dataclass(frozen=True)
class FlightMeta:
    master_index: int
    label: str  # header `label`: the issue name
    class_id: int  # header `class`: the issue class (1..19)
    before_after: int  # 1 = before maintenance, 0 = after
    target_class: int  # flight class ID. class if before_after == 1, else 0
    fold: int  # predefined fold. 0 = HOLDOUT
    group_key: str  # "predefined"
    group_id: int  # the group of the flight under the group key (= fold)
    length: int  # header flight_length
    date_diff: int

    @property
    def binary_label(self) -> int:
        return int(self.before_after)


def load_header(path=None, splits=None, splits_path=None):
    """Read the benchmark header. Check its checksum against the splits file. Return {master_index: FlightMeta}."""
    import pandas as pd

    path = Path(path or HEADER_CSV)
    splits = splits if splits is not None else load_splits(splits_path)
    want = splits.get("source", {}).get("header_sha256")
    have = sha256_file(path)
    if want and have != want:
        raise ValueError(f"{path} has sha256 {have}. The splits file was made from {want}. Stop.")
    df = pd.read_csv(path)
    out = {}
    cols = {c: df[c].to_numpy() for c in df.columns}
    need = [ID_COL, "label", "class", "before_after", "target_class", "fold", "flight_length", "date_diff"]
    missing = [c for c in need if c not in cols]
    if missing:
        raise KeyError(f"{path}: columns missing: {missing}")
    for i in range(len(df)):
        mi = int(cols[ID_COL][i])
        if mi in out:
            raise ValueError(f"{path}: duplicate {ID_COL} {mi}")
        fold = int(cols["fold"][i])
        out[mi] = FlightMeta(
            master_index=mi,
            label=str(cols["label"][i]),
            class_id=int(cols["class"][i]),
            before_after=int(cols["before_after"][i]),
            target_class=int(cols["target_class"][i]),
            fold=fold,
            group_key=GROUP_KEY,
            group_id=fold,
            length=int(cols["flight_length"][i]),
            date_diff=int(cols["date_diff"][i]),
        )
    return out


# ---------------------------------------------------------------------------------------------- parquet parts
def list_parts(parquet_dir=None):
    parts = sorted(Path(parquet_dir or PARQUET_DIR).glob("*.parquet"), key=natural_key)
    if not parts:
        raise FileNotFoundError(f"no *.parquet files in {parquet_dir or PARQUET_DIR}")
    return parts


def part_flight_ids(part):
    """The distinct flight ids of one part. Reads one column only."""
    import pyarrow.parquet as pq

    col = pq.read_table(part, columns=[ID_COL]).column(ID_COL).to_numpy()
    return np.unique(col.astype(np.int64))


def read_part_flights(part, channels, wanted=None):
    """Read one parquet part. Return {master_index: (x float32 (T, C), timestep int64 (T,), info)}.

    Rows of a flight are sorted by timestep (stable). `wanted` is a set of ids. Other flights are skipped.
    info: first timestep, whether the timesteps are contiguous (step of 1), whether any timestep repeats.
    """
    import pyarrow.parquet as pq

    tbl = pq.read_table(part, columns=list(channels) + [TS_COL, ID_COL])
    ids = tbl.column(ID_COL).to_numpy().astype(np.int64)
    ts = tbl.column(TS_COL).to_numpy().astype(np.int64)
    keep = None
    if wanted is not None:
        keep = np.isin(ids, np.fromiter(wanted, dtype=np.int64, count=len(wanted)))
        if not keep.any():
            return {}
    cols = []
    for c in channels:
        a = np.asarray(tbl.column(c).to_numpy(), dtype=np.float64)
        cols.append(a if keep is None else a[keep])
    if keep is not None:
        ids, ts = ids[keep], ts[keep]
    x_all = np.stack(cols, axis=1).astype(np.float32)
    order = np.lexsort((ts, ids))  # ids first, then timestep. lexsort is stable.
    ids, ts, x_all = ids[order], ts[order], x_all[order]
    cut = np.flatnonzero(np.diff(ids)) + 1
    starts = np.concatenate([[0], cut])
    ends = np.concatenate([cut, [len(ids)]])
    out = {}
    for s, e in zip(starts.tolist(), ends.tolist()):
        t = ts[s:e]
        d = np.diff(t)
        out[int(ids[s])] = (
            np.ascontiguousarray(x_all[s:e]),
            np.ascontiguousarray(t),
            {
                "ts_first": int(t[0]),
                "ts_contiguous": bool(d.size == 0 or np.all(d == 1)),
                "ts_duplicate": bool(d.size > 0 and np.any(d == 0)),
            },
        )
    return out


# ---------------------------------------------------------------------------------------------- the cache file
def npz_bytes_arrays(arrays) -> bytes:
    """The bytes of a stored .npz file with the given arrays (a dict name -> array, in this order).

    No compression. The zip dates and attributes are fixed, so equal arrays give equal bytes. np.load reads the file.
    """
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
        for name, arr in arrays.items():
            nb = io.BytesIO()
            arr = np.asarray(arr)
            np.lib.format.write_array(nb, np.ascontiguousarray(arr) if arr.ndim > 0 else arr, allow_pickle=False)  # a 0-d array stays 0-d
            zi = zipfile.ZipInfo(name + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_STORED
            zi.external_attr = 0o600 << 16
            zf.writestr(zi, nb.getvalue())
    return buf.getvalue()


def npz_bytes(x, timestep) -> bytes:
    """The bytes of a flight cache file: arrays x and timestep."""
    return npz_bytes_arrays({"x": x, "timestep": timestep})


def cache_path(master_index, cache_dir=None):
    return Path(cache_dir or CACHE_DIR) / f"{int(master_index)}.npz"


def read_cache_file(path):
    """(x float32 (T, C), timestep int64 (T,))."""
    with np.load(path, allow_pickle=False) as z:
        return z["x"], z["timestep"]


# ---------------------------------------------------------------------------------------------- P2.2
def causal_ffill(x):
    """Forward fill along axis 0. out[t] uses only x[:t + 1]. A leading NaN stays NaN."""
    x = np.asarray(x)
    if x.ndim != 2:
        raise ValueError("x must be 2-D (rows, channels)")
    t = x.shape[0]
    if t == 0:
        return x.copy()
    ok = ~np.isnan(x)
    idx = np.where(ok, np.arange(t)[:, None], 0)
    np.maximum.accumulate(idx, axis=0, out=idx)
    return np.take_along_axis(x, idx, axis=0)


def prepare_input(x_raw, mean, std):
    """(x_in float32 (T, C) with no NaN, miss bool (T, C)). `miss` is True where the raw value was not finite."""
    x = np.asarray(x_raw, dtype=np.float32)
    miss = ~np.isfinite(x)
    filled = causal_ffill(np.where(miss, np.float32(np.nan), x))
    mean32 = np.asarray(mean, dtype=np.float32)
    std32 = np.maximum(np.asarray(std, dtype=np.float64), STD_FLOOR).astype(np.float32)
    z = (filled - mean32) / std32
    z = np.where(np.isnan(z), np.float32(0.0), z).astype(np.float32, copy=False)
    return z, miss


# ---------------------------------------------------------------------------------------------- one flight
@dataclass
class Flight:
    x: np.ndarray  # (T, C) float32, raw, NaN where missing
    nan_mask: np.ndarray  # (T, C) bool
    meta: FlightMeta
    timestep: np.ndarray  # (T,) int64

    def model_input(self, mean, std):
        """P2.2. (x_in, miss). x_in has no NaN. miss equals nan_mask."""
        return prepare_input(self.x, mean, std)


class NgafidStore:
    """Channels, header, and the cache of one build. The one place that reads flights."""

    def __init__(self, cache_dir=None, header_path=None, splits_path=None, channels_path=None):
        self.cache_dir = Path(cache_dir or CACHE_DIR)
        self.splits = load_splits(splits_path)
        self.channels, self.groups = load_channels(channels_path)
        self.n_channels = len(self.channels)
        self.headers = load_header(header_path, self.splits)
        bench = set(benchmark_ids(self.splits))
        if set(self.headers) != bench:
            raise ValueError("the header and the splits file list different flights")
        self.holdout = frozenset(int(i) for i in self.splits["holdout"])
        self.dev = tuple(int(i) for i in self.splits["dev"])

    def meta(self, master_index) -> FlightMeta:
        return self.headers[int(master_index)]

    def load(self, master_index) -> Flight:
        mi = int(master_index)
        meta = self.meta(mi)
        p = cache_path(mi, self.cache_dir)
        if not p.is_file():
            raise FileNotFoundError(f"{p} is missing. Run scripts/build_ngafid_cache.py (it resumes where it stopped).")
        x, ts = read_cache_file(p)
        if x.ndim != 2 or x.shape[1] != self.n_channels or x.dtype != np.float32:
            raise ValueError(f"{p}: array {x.dtype}{x.shape}, expected float32 (T, {self.n_channels})")
        return Flight(x=x, nan_mask=~np.isfinite(x), meta=meta, timestep=ts)


def load_flight(master_index, store: NgafidStore) -> Flight:
    return store.load(master_index)
