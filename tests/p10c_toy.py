"""P10C test helpers: a toy model with the interface of FleetState, made-up flights, and a small repository root for the engine. Needs torch.

The toy is NOT a model of anything. It has the parts of the FleetState interface that the service uses (config, phase_delta, init_state, step, forward, heads, parameters),
and its parallel `forward` and its `step` are the same recurrence, so the service plumbing (row preparation with the carry, the phase machine, the running mean, the
conformal sets, the attribution, the store) can be tested without the real F*. The real F* runs only in the wiring check of the installer.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
GROUP_ORDER = ("operational", "monitoring", "mixed")
N_ISSUE = 19
SEED = 20261121


def load_channels():
    cfg = yaml.safe_load((ROOT / "configs" / "channels_ngafid.yaml").read_text(encoding="utf-8"))
    names = [c["name"] for c in cfg["channels"]]
    groups = {}
    for i, c in enumerate(cfg["channels"]):
        groups.setdefault(c["group"], []).append(i)
    return names, groups


class ToyFleet(nn.Module):
    """h_t = tanh(W [x_t, m_t] + U h_(t-1)); R = mean of h over the valid steps; two linear heads on R. Interface of models.fleetstate.FleetState (as far as the service goes)."""

    def __init__(self, group_sizes, d_model=8, seed=0, binary_bias=0.0, head_scale=1.0):
        super().__init__()
        self.group_sizes = {g: int(group_sizes[g]) for g in GROUP_ORDER}
        self.d_model = int(d_model)
        self.phase_delta = False
        self.backend = "ref"
        self.config = {"model": "toy", "group_sizes": dict(self.group_sizes), "d_model": self.d_model, "phase_delta": False, "backend": "ref"}
        g = torch.Generator().manual_seed(seed)
        n_in = 2 * sum(self.group_sizes.values())
        self.inp = nn.Linear(n_in, self.d_model)
        self.rec = nn.Linear(self.d_model, self.d_model, bias=False)
        self.binary_head = nn.Linear(self.d_model, 1)
        self.issue_head = nn.Linear(self.d_model, N_ISSUE)
        with torch.no_grad():
            for p in self.parameters():
                p.copy_(torch.randn(p.shape, generator=g) * 0.3)
            self.rec.weight.mul_(0.35)  # a contraction: a chaotic recurrence has no smooth integrated-gradients path
            self.binary_head.weight.mul_(head_scale)
            self.issue_head.weight.mul_(head_scale)
            self.binary_head.bias.fill_(float(binary_bias))

    @property
    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    def _x(self, inputs):
        xs = [inputs[f"x_{g}"] for g in GROUP_ORDER]
        ms = [inputs[f"m_{g}"] for g in GROUP_ORDER]
        x = torch.cat(xs, dim=-1)
        return torch.cat([x, torch.cat(ms, dim=-1).to(x.dtype)], dim=-1)

    def _heads(self, r):
        return self.binary_head(r).squeeze(-1), self.issue_head(r)

    def init_state(self, batch, device=None):
        device = device or self.binary_head.weight.device
        return {"ctx": [torch.zeros(batch, self.d_model, device=device)], "health": [], "swa": [],
                "sum": torch.zeros(batch, self.d_model, device=device, dtype=torch.float32), "count": torch.zeros(batch, device=device, dtype=torch.float32)}

    def step(self, row, state, valid=None):
        x = self._x(row)
        h_prev = state["ctx"][0]
        h = torch.tanh(self.inp(x) + self.rec(h_prev))
        w = torch.ones_like(state["count"]) if valid is None else valid.to(state["count"].dtype)
        total = state["sum"] + h.float() * w.unsqueeze(-1)
        count = state["count"] + w
        r = total / count.clamp(min=1.0).unsqueeze(-1)
        binary, issue = self._heads(r)
        return {"h": h, "R": r, "binary_logit": binary, "issue_logits": issue}, {"ctx": [h], "health": [], "swa": [], "sum": total, "count": count}

    def forward(self, inputs):
        x = self._x(inputs)
        b, t, _ = x.shape
        mask = inputs["length_mask"]
        h = torch.zeros(b, self.d_model, dtype=x.dtype, device=x.device)
        hs = []
        for i in range(t):
            h = torch.tanh(self.inp(x[:, i]) + self.rec(h))
            hs.append(h)
        hs = torch.stack(hs, dim=1)
        w = mask.to(hs.dtype).unsqueeze(-1)
        r = (hs * w).sum(dim=1) / w.sum(dim=1).clamp(min=1.0)
        binary, issue = self._heads(r)
        return {"binary_logit": binary, "issue_logits": issue, "R": r}


def make_toy(seed=0, **kw):
    names, groups = load_channels()
    return ToyFleet({g: len(ix) for g, ix in groups.items()}, seed=seed, **kw).eval()


# ---------------------------------------------------------------------------------------------- made-up flights
def default_stats():
    """Made-up mean and std per channel (plausible scale, not the real statistics)."""
    names, _ = load_channels()
    rng = np.random.default_rng(SEED)
    mean = rng.uniform(1.0, 100.0, len(names))
    std = rng.uniform(0.5, 20.0, len(names))
    for j, c in enumerate(names):
        if c == "AltMSL":
            mean[j], std[j] = 2500.0, 1200.0
        elif c == "IAS":
            mean[j], std[j] = 70.0, 35.0
        elif c == "VSpd":
            mean[j], std[j] = 0.0, 450.0
    return mean, std


def synth_flight(seed=0, t=480, missing=True):
    """A made-up flight, float64 (T, 23) in raw units, 1 Hz: taxi (60 s), take-off roll, climb at 1000 fpm, cruise, descent at 1000 fpm, approach, landing roll.
    The profile is the same for every t (the first t seconds; after 480 s the aircraft taxis). With `missing`: NaN cells, +-inf and a leading missing stretch."""
    names, _ = load_channels()
    rng = np.random.default_rng(seed)
    mean, std = default_stats()
    n = max(t, 520)
    x = mean[None, :] + rng.normal(size=(n, len(names))) * std[None, :] * 0.2
    field = 600.0
    alt = np.full(n, field)
    ias = np.full(n, 8.0)
    vs = np.zeros(n)
    ias[60:90] = np.linspace(40, 70, 30)
    for k in range(90, 260):  # climb at 1000 fpm = 16.7 ft/s
        alt[k] = alt[k - 1] + 1000.0 / 60.0
        ias[k], vs[k] = 85.0, 1000.0
    alt[260:320], ias[260:320] = alt[259], 110.0  # cruise
    for k in range(320, 440):  # descent at 1000 fpm
        alt[k] = alt[k - 1] - 1000.0 / 60.0
        ias[k], vs[k] = 90.0, -1000.0
    for k in range(440, 480):  # approach at 500 fpm until the field
        alt[k] = max(field, alt[k - 1] - 500.0 / 60.0)
        ias[k], vs[k] = 70.0, -500.0 if alt[k] > field else 0.0
    alt[480:] = field
    ias[480:] = 8.0
    alt += rng.normal(size=n) * 2.0
    ias += rng.normal(size=n) * 1.0
    vs += rng.normal(size=n) * 30.0
    for nme, col in (("AltMSL", alt), ("IAS", ias), ("VSpd", vs)):
        x[:, names.index(nme)] = col
    x = x[:t]
    if missing and t >= 160:
        x[:5, names.index("OAT")] = np.nan  # leading missing values
        x[40:47, names.index("E1 OilT")] = np.nan
        x[100, names.index("volt1")] = np.inf
        x[101, names.index("volt2")] = -np.inf
        x[150:158, names.index("E1 RPM")] = np.nan
    return x


def write_stats(path, mean, std, channels):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps({"channels": list(channels), "mean": [float(v) for v in mean], "std": [float(v) for v in std]}), encoding="utf-8")


def fake_read_stats(path):
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    d["mean"] = np.asarray(d["mean"], dtype=np.float64)
    d["std"] = np.asarray(d["std"], dtype=np.float64)
    return d


def sha256_file(path):
    h = hashlib.sha256()
    h.update(Path(path).read_bytes())
    return h.hexdigest()


def make_root(tmp_path, model=None, mean=None, std=None, clean_record=None):
    """A small repository root in tmp_path with the files that Engine.from_files reads: copies of the repository's configs, issue map, envelope file, NTSB counts,
    calibration and audit record, and made-up statistics, toy weights and a manifest that agrees with them. Returns (root, model, mean, std)."""
    root = Path(tmp_path) / "root"
    for rel in ("configs/channels_ngafid.yaml", "configs/plan_constants.yaml", "configs/audit_thresholds.yaml", "configs/phases.yaml", "grounding/issue_map.yaml",
                "grounding/ntsb_counts.json", "grounding/envelopes_c172s.yaml", "grounding/calibration.json", "docs/results/P8_clean.json"):
        dst = root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / rel, dst)
    if clean_record is not None:
        (root / "docs/results/P8_clean.json").write_text(json.dumps(clean_record), encoding="utf-8")
    model = model if model is not None else make_toy()
    names, _ = load_channels()
    m0, s0 = default_stats()
    mean = m0 if mean is None else mean
    std = s0 if std is None else std
    write_stats(root / "data/stats/ngafid_alldev.json", mean, std, names)
    (root / "weights").mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), root / "weights/fstar_alldev_s0.pt")
    (root / "configs/model_fstar.yaml").write_text(yaml.safe_dump({"model": "toy", "n_params": model.n_params, "d_model": model.d_model}), encoding="utf-8")
    man = {"schema": "p10_weights_manifest/1", "stats_file": "data/stats/ngafid_alldev.json", "stats_sha256": sha256_file(root / "data/stats/ngafid_alldev.json"),
           "models": {"Fstar": {"file": "weights/fstar_alldev_s0.pt", "sha256": sha256_file(root / "weights/fstar_alldev_s0.pt"), "n_params": model.n_params}}}
    (root / "weights/MANIFEST.json").write_text(json.dumps(man), encoding="utf-8")
    return root, model, mean, std


def build_toy_from_spec(name, sizes, backend):
    return ToyFleet({g: int(sizes[g]) for g in GROUP_ORDER}, seed=1).eval()  # weights are overwritten by the loaded file
