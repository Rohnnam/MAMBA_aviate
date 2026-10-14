"""P3.5. The inputs that a model gets. One function, used by every model and by the training script.

Keys of the input dict (data.datasets.split_channels):
    x_operational, x_monitoring, x_mixed   float32 (B, T, C_g)  z-scored values, no NaN
    m_operational, m_monitoring, m_mixed   bool    (B, T, C_g)  True where the raw value was missing
    phase       int64 (B, T)   heuristic phase id (data/phases.py). A0 and InceptionTime do not read it.
    length_mask bool  (B, T)   True on the valid steps. Padding is on the right.
    length      int64 (B,)
The targets are not inputs. `make_targets` returns them.
"""
from __future__ import annotations

from data.datasets import GROUP_ORDER, split_channels


def input_keys():
    return [f"{p}_{g}" for g in GROUP_ORDER for p in ("x", "m")] + ["phase", "length_mask", "length"]


def make_inputs(batch, groups, device=None):
    """split_channels, then move every tensor to `device`."""
    out = split_channels(batch, groups)
    if device is not None:
        out = {k: v.to(device, non_blocking=True) for k, v in out.items()}
    return out


def make_targets(batch, device=None):
    y_binary, y_class = batch["y_binary"], batch["y_class"]
    if device is not None:
        y_binary, y_class = y_binary.to(device), y_class.to(device)
    return y_binary, y_class
