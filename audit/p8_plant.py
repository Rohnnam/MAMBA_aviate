"""P8.2, P8.3, P8.9. The planted conditions of Table P8-B and the two masks of the control models. NumPy only. DEC-59 (b), (c).

An item is the dict of data.datasets.NgafidDataset: x float32 (T, C) (forward fill, z-score with the TRAIN statistics of the fold, still
missing = 0), miss bool (T, C) (True where the raw value was missing), phase int64 (T,), y_binary (1 = before), y_class, master_index,
fold. All functions return a changed copy; the item that was given is not touched.

Planted conditions (on before-flights only, except F6):
  F5  OAT + k * sigma_OAT.  sigma_OAT = the OAT standard deviation of the all-DEV stats file (the sigma of P8.4 too). In the z-scored
      input the shift is k * sigma_OAT / std_fold(OAT). It is added to every row from the first row with an observed OAT value; the
      rows before it have no value (0 in the input) and stay 0. It is the same as shifting the raw OAT before prepare_input.
  F7  linear drift on one channel: raw shift_t = F7_SIGMA * sigma_ch * t / (T - 1), t = row index of the whole flight. sigma_ch = the
      all-DEV std of the channel. Added in the z-scored input as for F5 (divided by std_fold(channel), from the first observed row).
  F6  not an item change: flights are removed (`keep_f6`): before-flights with a duration below the median, after-flights with a
      duration above the median. The median is the median duration of the TRAIN flights of fold 0 (before and after together). A
      flight at exactly the median is kept.
Control masks:
  op-only    channels of the groups monitoring and mixed: x = 0, miss = True at every step.
  mon-only   channels of the group operational: x = 0, miss = True at every step; phase = 0 at every step.
"""
from __future__ import annotations

import numpy as np


def _first_observed(miss_col):
    ok = ~np.asarray(miss_col, dtype=bool)
    return int(np.argmax(ok)) if ok.any() else None


def _copy(item):
    out = dict(item)
    out["x"] = np.array(item["x"], dtype=np.float32, copy=True)
    out["miss"] = np.array(item["miss"], dtype=bool, copy=True)
    out["phase"] = np.array(item["phase"], copy=True)
    return out


def shift_norm(k_sigma, sigma_dev, std_fold):
    """The shift in z-scored units: k_sigma * sigma_dev / std_fold."""
    if not std_fold > 0:
        raise ValueError("std_fold must be positive")
    return float(k_sigma) * float(sigma_dev) / float(std_fold)


def raw_oat_shift(k, sigma_oat_dev):
    """F5: the shift in raw OAT units (added to the oat_mean summary of a planted flight)."""
    return float(k) * float(sigma_oat_dev)


def plant_oat(item, k, sigma_oat_dev, std_fold_oat, oat_col):
    """F5 on one item. Only before-flights change."""
    out = _copy(item)
    if int(item["y_binary"]) != 1:
        return out
    f = _first_observed(out["miss"][:, oat_col])
    if f is not None:
        out["x"][f:, oat_col] += np.float32(shift_norm(k, sigma_oat_dev, std_fold_oat))
    return out


def plant_drift(item, f7_sigma, sigma_dev, std_fold, col):
    """F7 on one item. Only before-flights change."""
    out = _copy(item)
    if int(item["y_binary"]) != 1:
        return out
    t = out["x"].shape[0]
    f = _first_observed(out["miss"][:, col])
    if f is not None and t > 1:
        ramp = np.arange(t, dtype=np.float64) / (t - 1)
        out["x"][f:, col] += (shift_norm(f7_sigma, sigma_dev, std_fold) * ramp[f:]).astype(np.float32)
    return out


def keep_f6(y_binary, duration, median):
    """F6: boolean array, True = the flight stays. Before-flights stay when duration >= median, after-flights when duration <= median."""
    y = np.asarray(y_binary).astype(int)
    d = np.asarray(duration, dtype=np.float64)
    return np.where(y == 1, d >= median, d <= median)


def mask_channels(item, channels, zero_phase=False):
    """x = 0 and miss = True on `channels` at every step. zero_phase: phase = 0 at every step (mon-only)."""
    out = _copy(item)
    ch = np.asarray(sorted(int(c) for c in channels), dtype=np.int64)
    out["x"][:, ch] = 0.0
    out["miss"][:, ch] = True
    if zero_phase:
        out["phase"][:] = 0
    return out


class TransformedDataset:
    """Map-style dataset: base[i] passed through `fn`. It has the length of `ids` and exposes `.ids` (the list of master indices).

    `ids` may be a subset of base.ids (F6); the item for master index mi is base.item(mi). Not a torch Dataset subclass, which a
    DataLoader does not need; data.datasets.make_loader picks the NGAFID collate for anything that is not an NcmapssDataset.
    """

    def __init__(self, base, fn=None, ids=None):
        self.base = base
        self.fn = fn
        self.ids = [int(i) for i in (base.ids if ids is None else ids)]
        known = set(int(i) for i in base.ids)
        unknown = [i for i in self.ids if i not in known]
        if unknown:
            raise KeyError(f"flights that are not in the base dataset: {unknown[:5]}")

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        it = self.base.item(self.ids[i])
        return self.fn(it) if self.fn is not None else it

    def item(self, mi):
        it = self.base.item(int(mi))
        return self.fn(it) if self.fn is not None else it
