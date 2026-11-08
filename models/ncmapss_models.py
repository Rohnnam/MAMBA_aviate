"""P5.10. The N-CMAPSS models: F*-N and A0-N. A new file: the model code of P3 and P4 is locked and is not changed.

F*-N   the F* architecture of configs/model_fstar.yaml (the same class and the same builder as on NGAFID), with
         context stack input  = W   (4 channels)   -> the "operational" group of the model
         health stack input   = X_s (14 channels)  -> the "monitoring" group of the model
         the "mixed" group has 0 channels.
A0-N   the A0 architecture (one stack, 4 blocks) on concat(W, X_s), 18 channels.

Both are the locked classes (models/fleetstate.py, models/vanilla.py), built by the registry with N-CMAPSS group sizes. What is new is the output:
`RulNet` takes the pooled state R of the backbone and puts one linear layer on it, RUL = y_mean + y_std * (w . R + b), in float32. y_mean and y_std are the
mean and the standard deviation of the Y of the TRAIN segments. They are fixed numbers (buffers), not parameters. The loss is the MSE on the raw Y
(train/train_ncmapss.py), so the target is the raw Y with no cap (PLAN P5.9). The affine map only fixes the scale of the output: without it, a head that starts
at 0 needs thousands of steps to reach a RUL of 50 cycles, and an N-CMAPSS run has only about 600 steps (DEC-47).

The classification heads of the backbone (binary head, issue head) are not used here. Their parameters are switched off (requires_grad False).

N-CMAPSS has no missing value, so the mask inputs of the backbone are all False. They are kept because the backbone is the locked class and has them.
Phase-delta is off (PLAN D19). The inputs are W and X_s only (PLAN G5.4): `ncmapss_inputs` builds the input dict from the value tensor and nothing else.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import yaml

import models.grid  # noqa: F401  registers the grid names (A1x_d64_m1 is one of them)
from models.registry import build_model

ROOT = Path(__file__).resolve().parents[1]
FSTAR_YAML = ROOT / "configs" / "model_fstar.yaml"
N_W, N_XS = 4, 14  # PLAN 4.2 and the data card of DS02: W has alt, Mach, TRA, T2; X_s has 14 sensors
KINDS = ("fstar", "a0")
KIND_LABEL = {"fstar": "F*-N", "a0": "A0-N"}

# The names of the DS02 arrays that are NOT model inputs (docs/data_card_ncmapss.md, section 3). G5.4 checks that none of them is a channel of the model file.
THETA_NAMES = (
    "fan_eff_mod", "fan_flow_mod", "LPC_eff_mod", "LPC_flow_mod", "HPC_eff_mod", "HPC_flow_mod", "HPT_eff_mod", "HPT_flow_mod", "LPT_eff_mod", "LPT_flow_mod",
)
XV_NAMES = ("T40", "P30", "P45", "W21", "W22", "W25", "W31", "W32", "W48", "W50", "SmFan", "SmLPC", "SmHPC", "phi")
INPUT_KEYS = ("x_operational", "m_operational", "x_monitoring", "m_monitoring", "x_mixed", "m_mixed", "length_mask", "length")


def group_sizes(n_w=N_W, n_xs=N_XS):
    return {"operational": int(n_w), "monitoring": int(n_xs), "mixed": 0}


def load_fstar(path=None):
    d = yaml.safe_load(Path(path or FSTAR_YAML).read_text(encoding="utf-8"))
    for k in ("model", "lr", "batch_size", "phase_delta", "two_stack"):
        if k not in d:
            raise KeyError(f"{path or FSTAR_YAML}: no key {k!r}")
    return d


def ncmapss_inputs(batch, n_w=N_W, device=None):
    """The input dict of the locked models, from a batch of data.datasets.collate_ncmapss.

    batch["x"] is (B, T, n_w + n_xs): W first, then X_s. The labels (y, unit, cycle, fc, hs) are not inputs. The masks are False (no missing value).
    G5.4: the dict has exactly INPUT_KEYS, and the value widths are n_w (context stack) and n_xs (health stack)."""
    x = batch["x"]
    if x.ndim != 3 or x.shape[-1] <= n_w:
        raise ValueError(f"batch['x'] must be (B, T, {n_w} + n_xs), got {tuple(x.shape)}")
    b, t = x.shape[0], x.shape[1]
    w, xs = x[..., :n_w], x[..., n_w:]
    out = {
        "x_operational": w, "m_operational": torch.zeros(b, t, n_w, dtype=torch.bool, device=x.device),
        "x_monitoring": xs, "m_monitoring": torch.zeros(b, t, xs.shape[-1], dtype=torch.bool, device=x.device),
        "x_mixed": x[..., :0], "m_mixed": torch.zeros(b, t, 0, dtype=torch.bool, device=x.device),
        "length_mask": batch["length_mask"], "length": batch["length"],
    }
    assert tuple(out) == INPUT_KEYS, "G5.4: the model input has a key that is not in the list"
    if device is not None:
        out = {k: v.to(device, non_blocking=True) for k, v in out.items()}
    return out


class RulNet(nn.Module):
    """A locked backbone (F* or A0) with a RUL head. forward(inputs) -> {"rul": (B,), "R": (B, d)}."""

    def __init__(self, backbone, kind, y_mean=0.0, y_std=1.0):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        if backbone.config.get("phase_delta"):
            raise ValueError("phase-delta must be off for the N-CMAPSS models (PLAN D19)")
        if float(y_std) <= 0:
            raise ValueError("y_std must be positive")
        self.kind = kind
        self.backbone = backbone
        self.d_model = int(backbone.d_model)
        self.rul_head = nn.Linear(self.d_model, 1)
        self.register_buffer("y_mean", torch.tensor(float(y_mean), dtype=torch.float32))
        self.register_buffer("y_std", torch.tensor(float(y_std), dtype=torch.float32))
        for head in (backbone.binary_head, backbone.issue_head):  # not used here
            for p in head.parameters():
                p.requires_grad_(False)
        self.config = {
            "model": KIND_LABEL[kind], "backbone": backbone.config, "head": "linear d_model -> 1, float32, RUL = y_mean + y_std * head(R)",
            "y_mean": float(y_mean), "y_std": float(y_std), "input_groups": group_sizes(),
        }

    def encode(self, inputs):
        """(h, length_mask) of the backbone: h (B, T, d)."""
        return self.backbone.encode(inputs)

    def forward(self, inputs):
        h, mask = self.backbone.encode(inputs)
        r = self.backbone.pool(h, mask)  # float32, masked mean over the valid steps
        with torch.autocast(device_type=r.device.type, enabled=False):
            z = self.rul_head(r.float()).squeeze(-1)
        return {"rul": self.y_mean + self.y_std * z, "R": r}

    @property
    def n_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_rul_model(kind, y_mean=0.0, y_std=1.0, backend="auto", fstar_path=None, n_w=N_W, n_xs=N_XS):
    """F*-N (kind "fstar") or A0-N (kind "a0")."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    sizes = group_sizes(n_w, n_xs)
    if kind == "fstar":
        f = load_fstar(fstar_path)
        if f["phase_delta"] or not f["two_stack"]:
            raise ValueError("configs/model_fstar.yaml has phase-delta on, or no two-stack partition: F*-N needs the F* of DEC-46 (no phase-delta, two stacks)")
        backbone = build_model(f["model"], sizes, backend=backend)
    else:
        backbone = build_model("A0", sizes, backend=backend)
    return RulNet(backbone, kind, y_mean, y_std)


def learning_rate(kind, fstar_path=None):
    """The learning rate of the model family: F* from configs/model_fstar.yaml, A0 from configs/plan_constants.yaml (PLAN 4.3). No N-CMAPSS tuning."""
    if kind == "fstar":
        return float(load_fstar(fstar_path)["lr"])
    from models.registry import load_constants

    return float(load_constants()["architecture"]["A0"]["lr"])
