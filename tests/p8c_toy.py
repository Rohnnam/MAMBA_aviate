"""A toy model with the interface of FleetState, and the patches that let the suite trainer and the statistics program run on made-up flights. Needs torch."""
import numpy as np
import torch
from torch import nn

import p8c_rig as rig


class Toy(nn.Module):
    """Causal stand-in with the interface of FleetState: eval-mode, no interaction between the flights of a batch, differentiable in x."""

    def __init__(self, d=8):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.ctx = nn.Linear(2 * len(rig.OP), d)
        self.health = nn.Linear(2 * (len(rig.MON) + len(rig.MIX)) + d, d)
        self.head = nn.Linear(d, 1)
        self.issue = nn.Linear(d, 19)
        for p in self.parameters():
            p.data = torch.randn(p.shape, generator=g) * 0.3
        self.config = {"model": "toy", "group_sizes": {g_: len(ix) for g_, ix in rig.GROUPS.items()}, "backend": "ref"}

    def forward(self, inp):
        lm = inp["length_mask"]

        def cat(gs):
            x = torch.cat([inp[f"x_{g}"] for g in gs], -1)
            return torch.cat([x, torch.cat([inp[f"m_{g}"] for g in gs], -1).to(x.dtype)], -1)

        c = torch.tanh(self.ctx(cat(["operational"])))
        cs = torch.cumsum(c, 1) / torch.arange(1, c.shape[1] + 1, device=c.device).view(1, -1, 1)
        h = torch.tanh(self.health(torch.cat([cat(["monitoring", "mixed"]), cs], -1)))
        m = lm.to(torch.float32).unsqueeze(-1)
        r = (h.float() * m).sum(1) / m.sum(1).clamp(min=1.0)
        r = r.to(self.head.weight.dtype)
        return {"binary_logit": self.head(r).squeeze(-1), "issue_logits": self.issue(r), "R": r}


class FakeStore:
    holdout = frozenset({9999})
    channels = list(rig.CHANNELS)
    dev = list(range(0, 48)) + list(range(100, 124))


def patch_world(monkeypatch, ctx=None, train_ids=None):
    """Patch the store, the channel groups, the fold check, the context and the model builder. Returns a holder with the context and the last model built."""
    from audit import p8_suite as su
    from data import datasets as ds
    from data import ngafid as ng
    import models.registry as reg
    import train.checks as chk

    holder = {"ctx": ctx or rig.make_ctx(), "model": None, "store": FakeStore()}
    monkeypatch.setattr(ng, "NgafidStore", lambda: holder["store"], raising=False)
    monkeypatch.setattr(chk, "check_fold", lambda s, kind, k: {"kind": kind, "fold": int(k), "n_train": 48, "n_val": 24})
    monkeypatch.setattr(ds, "channel_groups", lambda s: {g: torch.tensor(ix) for g, ix in rig.GROUPS.items()})
    monkeypatch.setattr(su, "load_context", lambda store, root, fold=0, table_dir=None: holder["ctx"])

    def build(name, group_sizes, backend="auto"):
        assert group_sizes == {g: len(ix) for g, ix in rig.GROUPS.items()}
        holder["model"] = Toy()
        return holder["model"]

    monkeypatch.setattr(reg, "build_model", build)
    return holder
