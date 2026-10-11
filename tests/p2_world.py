"""A small fake NGAFID world for the P2 tests. It has the real layout and the real column names.

    <root>/data/raw/ngafid/all_flights/one_parq/part.<i>.parquet    23 channels (double), timestep, cluster, Master Index
    <root>/data/raw/ngafid/2days/flight_header.csv                  the benchmark header (real column names)
    <root>/data/splits/ngafid_splits.json                           same keys as the real splits file
    <root>/data/cache/ngafid                                        empty cache directory

`World.truth[master_index]` is the float32 array that a correct reader must return (NaN where the value is missing).
Part 0 has sorted rows. Odd parts have their rows shuffled. Some flights are not in the benchmark.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

REPO = Path(__file__).resolve().parents[1]
CHANNELS_YAML = REPO / "configs" / "channels_ngafid.yaml"


def channel_names():
    cfg = yaml.safe_load(CHANNELS_YAML.read_text(encoding="utf-8"))
    return [c["name"] for c in cfg["channels"]]


@dataclass
class World:
    root: Path
    parquet_dir: Path
    header_path: Path
    splits_path: Path
    channels_path: Path
    cache_dir: Path
    manifest_path: Path
    channels: list
    truth: dict = field(default_factory=dict)  # master_index -> float32 (T, C), rows in timestep order
    truth_ts: dict = field(default_factory=dict)  # master_index -> int64 (T,)
    part_of: dict = field(default_factory=dict)  # master_index -> part file name
    splits: dict = field(default_factory=dict)
    bench: list = field(default_factory=list)
    extra: list = field(default_factory=list)
    quirk_ids: dict = field(default_factory=dict)

    @property
    def dev(self):
        return [int(i) for i in self.splits["dev"]]

    @property
    def holdout(self):
        return [int(i) for i in self.splits["holdout"]]


def _flight_array(rng, t, n_ch, mi, nan_style):
    base = 10.0 * np.arange(n_ch) + 3.0
    scale = 1.0 + np.arange(n_ch)
    x = base + scale * rng.standard_normal((t, n_ch))
    if nan_style == "none":
        return x
    # short runs of missing values, plus a leading run in one channel, plus one channel that is missing for the whole flight
    for c in range(n_ch):
        if rng.random() < 0.3:
            s = int(rng.integers(0, max(1, t - 5)))
            x[s : s + int(rng.integers(1, 6)), c] = np.nan
    x[: int(rng.integers(0, 4)), int(rng.integers(0, n_ch))] = np.nan
    if mi % 7 == 0:
        x[:, int(rng.integers(0, n_ch))] = np.nan
    return x


def make_world(
    root,
    n_parts=4,
    flights_per_part=6,
    n_extra=2,
    length=(40, 90),
    seed=0,
    nan_style="runs",
    quirks=None,
):
    """Write a fake world under `root`. Return a World.

    quirks: dict name -> position in the sorted list of benchmark flights. World.quirk_ids gives the Master Index of each.
            Benchmark flight k is DEV when k % 5 != 0 and HOLDOUT when k % 5 == 0.
            "gap": the timestep skips a value. "dup": a timestep repeats. "inf": one +inf value.
            "short_header": the header length is one too large.
    """
    quirks = quirks or {}
    root = Path(root)
    rng = np.random.default_rng(seed)
    names = channel_names()
    n_ch = len(names)
    pdir = root / "data/raw/ngafid/all_flights/one_parq"
    pdir.mkdir(parents=True, exist_ok=True)
    (root / "data/raw/ngafid/2days").mkdir(parents=True, exist_ok=True)
    (root / "data/splits").mkdir(parents=True, exist_ok=True)
    (root / "configs").mkdir(parents=True, exist_ok=True)
    cache_dir = root / "data/cache/ngafid"
    cache_dir.mkdir(parents=True, exist_ok=True)
    (root / "configs/channels_ngafid.yaml").write_text(CHANNELS_YAML.read_text(encoding="utf-8"), encoding="utf-8")

    w = World(
        root=root,
        parquet_dir=pdir,
        header_path=root / "data/raw/ngafid/2days/flight_header.csv",
        splits_path=root / "data/splits/ngafid_splits.json",
        channels_path=root / "configs/channels_ngafid.yaml",
        cache_dir=cache_dir,
        manifest_path=root / "data/cache/ngafid.manifest.json",
        channels=names,
    )

    total = n_parts * flights_per_part
    master = sorted(int(v) for v in rng.choice(np.arange(100, 100 + 5 * total), size=total, replace=False))
    rng.shuffle(master)  # which flight is in which part is not sorted by id
    n_bench = total - n_extra
    bench_ids = set(master[:n_bench])
    w.bench = sorted(bench_ids)
    w.extra = sorted(set(master) - bench_ids)
    qid = {name: w.bench[pos] for name, pos in quirks.items()}
    w.quirk_ids = dict(qid)

    for p in range(n_parts):
        ids_here = master[p * flights_per_part : (p + 1) * flights_per_part]
        id_col, ts_col, cl_col = [], [], []
        chan = [[] for _ in range(n_ch)]
        for mi in ids_here:
            t = int(rng.integers(length[0], length[1] + 1))
            x = _flight_array(rng, t, n_ch, mi, nan_style)
            ts = np.arange(t, dtype=np.int64)
            if mi == qid.get("gap"):
                ts[t // 2 :] += 1
            if mi == qid.get("dup"):
                ts[t // 2] = ts[t // 2 - 1]
            if mi == qid.get("inf"):
                x[3, 2] = np.inf
            # truth: rows in (timestep, original order) order, float32
            order = np.argsort(ts, kind="stable")
            w.truth[mi] = np.ascontiguousarray(x[order].astype(np.float32))
            w.truth_ts[mi] = ts[order].copy()
            w.part_of[mi] = f"part.{p}.parquet"
            id_col.append(np.full(t, mi, dtype=np.int64))
            ts_col.append(ts)
            cl_col.append(np.full(t, "c1", dtype=object))
            for c in range(n_ch):
                chan[c].append(x[:, c])
        ids = np.concatenate(id_col)
        ts = np.concatenate(ts_col)
        cl = np.concatenate(cl_col)
        cols = [np.concatenate(chan[c]) for c in range(n_ch)]
        perm = np.arange(len(ids))
        if p % 2 == 1:
            rng.shuffle(perm)  # odd parts: rows in random order
        arrays, fields = [], []
        for c, nm in enumerate(names):
            a = cols[c][perm]
            # missing values: half stored as null, half as NaN
            nan_pos = np.isnan(a)
            as_null = nan_pos & (rng.random(len(a)) < 0.5)
            vals = np.where(as_null, 0.0, a)  # NaN cells that are not null stay NaN
            arrays.append(pa.array(vals, mask=as_null, type=pa.float64()))
            fields.append(pa.field(nm, pa.float64()))
        arrays += [pa.array(ts[perm], type=pa.int64()), pa.array(cl[perm].astype(str), type=pa.large_string()), pa.array(ids[perm], type=pa.int64())]
        fields += [pa.field("timestep", pa.int64()), pa.field("cluster", pa.large_string()), pa.field("Master Index", pa.int64())]
        tbl = pa.Table.from_arrays(arrays, schema=pa.schema(fields))
        # Like the real parts (P1 inspect: pandas_index_columns = ["Master Index"]): the file carries pandas metadata that
        # names Master Index as the index. pyarrow still sees a plain column; pandas moves it to the index.
        probe = tbl.slice(0, 1).to_pandas().set_index("Master Index")
        meta = pa.Table.from_pandas(probe).schema.metadata[b"pandas"]
        tbl = tbl.replace_schema_metadata({b"pandas": meta})
        pq.write_table(tbl, pdir / f"part.{p}.parquet")

    # header and splits for the benchmark flights
    rows = []
    for k, mi in enumerate(w.bench):
        ba = k % 2
        cls = 1 + (k % 3)
        length_h = len(w.truth[mi])
        if mi == qid.get("short_header"):
            length_h += 1
        rows.append(
            {
                "Master Index": mi,
                "before_after": ba,
                "date_diff": [-2, -1, 1, 2][k % 4],
                "flight_length": length_h,
                "label": f"issue {cls}",
                "hierarchy": "",
                "fold": k % 5,
                "class": cls,
                "target_class": cls if ba == 1 else 0,
                "hclass": 0,
            }
        )
    hdr = pd.DataFrame(rows)
    hdr.to_csv(w.header_path, index=False)
    dev = [int(r["Master Index"]) for r in rows if r["fold"] != 0]
    holdout = [int(r["Master Index"]) for r in rows if r["fold"] == 0]
    dev_folds = {str(k): sorted(int(r["Master Index"]) for r in rows if r["fold"] == k + 1) for k in range(4)}
    perm = np.random.default_rng(seed + 1).permutation(len(dev))
    rnd = {str(k): sorted(dev[j] for j in perm[k::4]) for k in range(4)}  # RANDOM folds differ from the predefined folds
    w.splits = {
        "schema": "ngafid_splits/1",
        "group_key": "predefined",
        "n_dev_folds": 4,
        "source": {"header": "data/raw/ngafid/2days/flight_header.csv", "header_sha256": hashlib.sha256(w.header_path.read_bytes()).hexdigest()},
        "holdout": sorted(holdout),
        "dev": sorted(dev),
        "dev_folds": dev_folds,
        "random_folds": rnd,
    }
    w.splits_path.write_text(json.dumps(w.splits), encoding="utf-8")
    return w
