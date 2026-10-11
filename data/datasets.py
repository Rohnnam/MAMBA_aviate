"""P2.11. Datasets and batches (PyTorch) for NGAFID and N-CMAPSS.

NGAFID item (one flight)
    x            float32 (T, C)   model input: causal forward fill, z-score with TRAIN statistics, still-missing values = 0 (P2.2)
    miss         bool    (T, C)   True where the raw value was missing (NaN, null, or inf). Same positions as the cache's NaN mask.
    phase        int64   (T,)     phase id 0..5 (data/phases.py). Computed from the raw AltMSL, IAS, VSpd of the flight, causally.
    y_binary     int             1 = before maintenance, 0 = after
    y_class      int             flight class ID: the issue class (1..19) of a before-flight, 0 for an after-flight
    master_index, fold

NGAFID batch (collate_ngafid)
    Flights are padded on the right to the longest flight of the batch (P2.11).
    x            float32 (B, Tmax, C)   padded steps are 0
    miss         bool    (B, Tmax, C)   padded steps are False (a padded step is "no step", not a missing value)
    phase        int64   (B, Tmax)      padded steps are 0. They are marked by length_mask. Phase id 0 is a real phase (TAXI),
                                        so only length_mask tells a padded step from a real one.
    length       int64   (B,)
    length_mask  bool    (B, Tmax)      True on the valid steps
    y_binary, y_class, master_index, fold   int64 (B,)
    split_channels(batch, groups) gives the three channel groups of P3.5 (operational, monitoring, mixed) with their masks.

N-CMAPSS item (one segment = one (unit, cycle))
    x            float32 (T, 18)  W (4 columns) then X_s (14 columns), z-score with the TRAIN-unit statistics. No theta. No X_v.
    y            float32          RUL of the segment (raw)
    unit, cycle, fc, hs           A. Metadata for evaluation and grouping. NOT model inputs.
N-CMAPSS batch: x (B, Tmax, 18) padded with 0, length, length_mask, y (B,), unit, cycle, fc, hs.

Guards
    R14: NgafidDataset refuses a HOLDOUT flight unless holdout_ok=True. Only P11.1 sets it.
    R15: NcmapssDataset refuses the EVAL split unless eval_ok=True. EVAL is never used for selection or fit.
    G2.3 at run time: fold_datasets checks that the statistics file of the fold lists exactly the TRAIN flights of that fold.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from data import ncmapss as nc
from data import ngafid as ng
from data import stats as st
from data.phases import PhaseConfig, load_phase_config, segment_phases

PAD_PHASE = 0
PHASE_CHANNELS = ("AltMSL", "IAS", "VSpd")  # the only raw channels the phase machine reads
GROUP_ORDER = ("operational", "monitoring", "mixed")

STATS_FILE = {"dev": "ngafid_fold{k}.json", "random": "ngafid_randfold{k}.json"}
ALLDEV_FILE = "ngafid_alldev.json"


# ---------------------------------------------------------------------------------------------- padding
def pad_stack(arrays, fill, dtype):
    """Stack arrays of shape (T_i, ...) into (B, Tmax, ...). The same trailing shape is required. Returns (out, lengths)."""
    if len(arrays) == 0:
        raise ValueError("an empty batch")
    tail = arrays[0].shape[1:]
    lengths = np.array([a.shape[0] for a in arrays], dtype=np.int64)
    out = np.full((len(arrays), int(lengths.max())) + tail, fill, dtype=dtype)
    for i, a in enumerate(arrays):
        if a.shape[1:] != tail:
            raise ValueError(f"item {i} has shape {a.shape}, expected (T,) + {tail}")
        out[i, : a.shape[0]] = a
    return out, lengths


def length_mask(lengths, t_max=None):
    lengths = np.asarray(lengths, dtype=np.int64)
    t_max = int(lengths.max()) if t_max is None else int(t_max)
    return np.arange(t_max)[None, :] < lengths[:, None]


# ---------------------------------------------------------------------------------------------- NGAFID
class NgafidDataset(Dataset):
    """Flights of the NGAFID cache as model inputs. `mean` and `std` are the TRAIN statistics (one value per channel)."""

    def __init__(self, store: ng.NgafidStore, ids, mean, std, phase_config: PhaseConfig | None = None, holdout_ok=False):
        self.store = store
        self.ids = [int(i) for i in ids]
        if len(set(self.ids)) != len(self.ids):
            raise ValueError("a flight is listed twice")
        unknown = [i for i in self.ids if i not in store.headers]
        if unknown:
            raise KeyError(f"flights that are not in the benchmark: {unknown[:5]}")
        held = [i for i in self.ids if i in store.holdout]
        if held and not holdout_ok:
            raise PermissionError(f"{len(held)} HOLDOUT flights (first: {held[0]}). The HOLDOUT is sealed until P11.1 (R14).")
        self.mean = np.asarray(mean, dtype=np.float64)
        self.std = np.asarray(std, dtype=np.float64)
        if self.mean.shape != (store.n_channels,) or self.std.shape != (store.n_channels,):
            raise ValueError(f"mean and std must have {store.n_channels} values")
        self.phase_config = phase_config or load_phase_config()
        missing = [c for c in PHASE_CHANNELS if c not in store.channels]
        if missing:
            raise KeyError(f"channels {missing} are not in the channel file. The phase machine needs them.")
        self.phase_cols = [store.channels.index(c) for c in PHASE_CHANNELS]

    def __len__(self):
        return len(self.ids)

    def item(self, mi):
        fl = self.store.load(mi)
        x, miss = ng.prepare_input(fl.x, self.mean, self.std)
        a, i, v = (np.where(fl.nan_mask[:, c], np.nan, fl.x[:, c]) for c in self.phase_cols)  # inf is missing here too
        phase = segment_phases(a, i, v, self.phase_config).astype(np.int64)
        m = fl.meta
        return {
            "x": x,
            "miss": miss,
            "phase": phase,
            "y_binary": int(m.before_after),
            "y_class": int(m.target_class),
            "master_index": int(m.master_index),
            "fold": int(m.fold),
        }

    def __getitem__(self, i):
        return self.item(self.ids[i])


def collate_ngafid(items):
    """List of items -> batch of tensors (see the module docstring)."""
    x, lengths = pad_stack([it["x"] for it in items], 0.0, np.float32)
    miss, l2 = pad_stack([it["miss"] for it in items], False, bool)
    phase, l3 = pad_stack([it["phase"] for it in items], PAD_PHASE, np.int64)
    if not (np.array_equal(lengths, l2) and np.array_equal(lengths, l3)):
        raise ValueError("x, miss, and phase have different lengths in an item")
    out = {"x": x, "miss": miss, "phase": phase, "length": lengths, "length_mask": length_mask(lengths, x.shape[1])}
    for k in ("y_binary", "y_class", "master_index", "fold"):
        out[k] = np.array([it[k] for it in items], dtype=np.int64)
    return {k: torch.from_numpy(v) for k, v in out.items()}


def channel_groups(store: ng.NgafidStore):
    """{group name: LongTensor of channel indices} for operational, monitoring, mixed (P3.5). Every channel is in one group."""
    out = {}
    for g in GROUP_ORDER:
        if g not in store.groups:
            raise KeyError(f"channel group {g!r} is not in the channel file")
        out[g] = torch.tensor(store.groups[g], dtype=torch.long)
    if sorted(int(i) for g in out.values() for i in g.tolist()) != list(range(store.n_channels)):
        raise ValueError("the channel groups do not cover every channel exactly once")
    return out


def split_channels(batch, groups):
    """The inputs of P3.5: x_<group> and m_<group> for each group, plus phase, length_mask, and length."""
    out = {}
    for g, idx in groups.items():
        out[f"x_{g}"] = batch["x"].index_select(2, idx)
        out[f"m_{g}"] = batch["miss"].index_select(2, idx)
    out["phase"] = batch["phase"]
    out["length_mask"] = batch["length_mask"]
    out["length"] = batch["length"]
    return out


def stats_path(kind, k=None, stats_dir=None):
    d = Path(stats_dir or ng.STATS_DIR)
    if kind == "alldev":
        return d / ALLDEV_FILE
    if kind not in STATS_FILE:
        raise ValueError(f"kind must be 'dev', 'random', or 'alldev', not {kind!r}")
    return d / STATS_FILE[kind].format(k=int(k))


def load_stats(path, store: ng.NgafidStore):
    s = st.read_stats(path)
    if s["channels"] != store.channels:
        raise ValueError(f"{path}: the channels differ from the channel file")
    return s


def fold_datasets(store: ng.NgafidStore, kind, k, stats_dir=None, phase_config=None):
    """(train_dataset, val_dataset) of a fold. Both use the TRAIN statistics of that fold.

    Stops if the statistics file does not list exactly the TRAIN flights of the fold (G2.3 at run time).
    """
    train, val = ng.fold_split(store.splits, kind, k)
    path = stats_path(kind, k, stats_dir)
    s = load_stats(path, store)
    if s["train_flight_ids"] != train:
        raise ValueError(f"{path} does not list exactly the TRAIN flights of {kind} fold {k}")
    tr = NgafidDataset(store, train, s["mean"], s["std"], phase_config)
    va = NgafidDataset(store, val, s["mean"], s["std"], phase_config)
    return tr, va


def alldev_dataset(store: ng.NgafidStore, ids, stats_dir=None, phase_config=None, holdout_ok=False):
    """A dataset over `ids` with the all-DEV statistics (P2.5). For the final fits (P10, P11)."""
    s = load_stats(stats_path("alldev", stats_dir=stats_dir), store)
    if s["train_flight_ids"] != sorted(int(i) for i in store.dev):
        raise ValueError("the all-DEV statistics file does not list exactly the DEV flights")
    return NgafidDataset(store, ids, s["mean"], s["std"], phase_config, holdout_ok=holdout_ok)


# ---------------------------------------------------------------------------------------------- N-CMAPSS
class NcmapssDataset(Dataset):
    """Segments of one split of the N-CMAPSS model file. Inputs are W and X_s only (G2.7)."""

    def __init__(self, store: nc.NcmapssStore, split, mean, std, eval_ok=False):
        if split not in nc.SPLIT_CODE:
            raise ValueError(f"split must be one of {sorted(nc.SPLIT_CODE)}")
        if split == "eval" and not eval_ok:
            raise PermissionError("the EVAL units are for evaluation only (R15). Pass eval_ok=True for the final evaluation.")
        self.store = store
        self.split = split
        self.index = store.indices(split)
        self.mean = np.asarray(mean, dtype=np.float64)
        self.std = np.asarray(std, dtype=np.float64)
        n = len(store.channels)
        if self.mean.shape != (n,) or self.std.shape != (n,):
            raise ValueError(f"mean and std must have {n} values")

    def __len__(self):
        return int(self.index.size)

    def __getitem__(self, i):
        seg = self.store.segment(int(self.index[i]))
        x = nc.normalize(np.concatenate([seg.w, seg.x_s], axis=1), self.mean, self.std)
        return {"x": x, "y": float(seg.y), "unit": seg.unit, "cycle": seg.cycle, "fc": seg.fc, "hs": seg.hs}


def collate_ncmapss(items):
    x, lengths = pad_stack([it["x"] for it in items], 0.0, np.float32)
    out = {"x": x, "length": lengths, "length_mask": length_mask(lengths, x.shape[1]), "y": np.array([it["y"] for it in items], dtype=np.float32)}
    for k in ("unit", "cycle", "fc", "hs"):
        out[k] = np.array([it[k] for it in items], dtype=np.int64)
    return {k: torch.from_numpy(v) for k, v in out.items()}


def ncmapss_stats(store: nc.NcmapssStore, path=None):
    """TRAIN-unit statistics of the N-CMAPSS model file. Stops if the file was not made from the TRAIN units of the split."""
    s = st.read_stats(path or nc.STATS_JSON)
    if s["kind"] != "ncmapss_train":
        raise ValueError(f"{path or nc.STATS_JSON}: kind is {s['kind']!r}, expected 'ncmapss_train'")
    if s["channels"] != store.channels:
        raise ValueError("the N-CMAPSS statistics and the model file have different channels")
    if sorted(s["train_groups"]) != sorted(int(u) for u in store.splits["train_units"]):
        raise ValueError("the N-CMAPSS statistics do not list exactly the TRAIN units")
    want = sorted(store.key(int(i)) for i in store.indices("train"))
    if s["train_flight_ids"] != want:
        raise ValueError("the N-CMAPSS statistics do not list exactly the TRAIN segments")
    return s


def ncmapss_datasets(store: nc.NcmapssStore, stats_path_=None):
    """(train, val) datasets with TRAIN statistics. EVAL is built separately, with eval_ok=True."""
    s = ncmapss_stats(store, stats_path_)
    return NcmapssDataset(store, "train", s["mean"], s["std"]), NcmapssDataset(store, "val", s["mean"], s["std"])


# ---------------------------------------------------------------------------------------------- loader
def make_loader(ds, batch_size, shuffle=False, seed=0, num_workers=0, drop_last=False):
    """A DataLoader with the right collate. A shuffled loader uses its own generator with `seed` (the order does not depend on global state)."""
    g = None
    if shuffle:
        g = torch.Generator()
        g.manual_seed(int(seed))
    collate = collate_ncmapss if isinstance(ds, NcmapssDataset) else collate_ngafid
    return DataLoader(
        ds, batch_size=int(batch_size), shuffle=bool(shuffle), generator=g, num_workers=int(num_workers), collate_fn=collate,
        drop_last=bool(drop_last),
    )
