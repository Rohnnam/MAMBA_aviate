"""P6.1, P6.2 (DEC-50 c). The inputs and the builder of F1 (time shortcut) and F2 (context only). A new file: P5 is locked.

Both are the F*-N model (models/ncmapss_models.py, F* of DEC-46: two stacks, Mamba-1, d_model 64, 2 context blocks, 4 health blocks) with a different
health-stack input. The context stack gets W in both (4 channels, z-scored with the TRAIN statistics, as in F*-N).

F1  health stack input: 1 channel, c / c_max at every step of the cycle. c = the cycle number of the engine. c_max = the largest cycle number among the
    TRAIN segments (89 on DS02, computed here from the model file). The channel is not z-scored. Its mask is False.
    health_in takes 2 + 64 inputs instead of 28 + 64, so F1 has 26 * 64 = 1,664 parameters fewer than F*-N.
F2  health stack input: 14 channels of zeros (masks False). The architecture is that of F*-N.

The cycle number is an input of F1 only. It comes from the model file (segment key), not from the analysis file (G6.3: no theta, no X_v).
The EVAL units are never read here (R15). P6B reads them when it extracts the representations.
"""
from __future__ import annotations

import numpy as np

from data import ncmapss as nc
from data.datasets import NcmapssDataset
from models.ncmapss_models import N_W, N_XS, build_rul_model, group_sizes

VARIANTS = ("f1", "f2")
RUN_PREFIX = {"f1": "F1", "f2": "F2"}
LABEL = {"f1": "F1 (time shortcut)", "f2": "F2 (context only)"}
N_HEALTH = {"f1": 1, "f2": N_XS}  # channels of the health stack input
EXPECTED_PARAMS = {"f1": 205_441, "f2": 207_105}  # F*-N has 207,105 (DEC-47 preflight); F1 has 26 * 64 = 1,664 fewer


def c_max_of(store) -> int:
    """The largest cycle number among the TRAIN segments."""
    idx = store.indices("train")
    if idx.size == 0:
        raise ValueError("the store has no TRAIN segment")
    return int(np.max(store.arrays["cycle"][idx]))


def extra_channels(variant, n_steps, cycle, c_max) -> np.ndarray:
    """The health-stack input of one segment. Shape (n_steps, N_HEALTH[variant]), float32."""
    if variant == "f1":
        return np.full((int(n_steps), 1), float(cycle) / float(c_max), dtype=np.float32)
    if variant == "f2":
        return np.zeros((int(n_steps), N_XS), dtype=np.float32)
    raise ValueError(f"variant must be one of {VARIANTS}, not {variant!r}")


class P6Dataset(NcmapssDataset):
    """Segments of one split. x = [W (4, z-scored with the TRAIN statistics), health channels of the variant]. The batches have the layout of F*-N
    (W first, then the health channels), so train.train_ncmapss.fit_rul and models.ncmapss_models.ncmapss_inputs work as they are."""

    def __init__(self, store, split, mean, std, variant, eval_ok=False):
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, not {variant!r}")
        super().__init__(store, split, mean, std, eval_ok=eval_ok)
        self.variant = variant
        self.c_max = c_max_of(store)

    def __getitem__(self, i):
        seg = self.store.segment(int(self.index[i]))
        w = nc.normalize(seg.w, self.mean[:N_W], self.std[:N_W])
        x = np.concatenate([w, extra_channels(self.variant, w.shape[0], seg.cycle, self.c_max)], axis=1)
        return {"x": x.astype(np.float32, copy=False), "y": float(seg.y), "unit": seg.unit, "cycle": seg.cycle, "fc": seg.fc, "hs": seg.hs}


def build_p6_model(variant, y_mean, y_std, backend="auto"):
    """F1 or F2: the F*-N model with N_HEALTH[variant] health channels."""
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}, not {variant!r}")
    model = build_rul_model("fstar", y_mean, y_std, backend=backend, n_w=N_W, n_xs=N_HEALTH[variant])
    model.config["model"] = LABEL[variant]
    model.config["input_groups"] = group_sizes(N_W, N_HEALTH[variant])  # the record must say what this model has
    return model
