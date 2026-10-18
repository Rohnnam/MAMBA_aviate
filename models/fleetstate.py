"""P4A. FleetState, two-stack partition (PLAN P4A). Registered here as "A1" (PLAN P5.4: A1 = two-stack only).

Context stack   L_C blocks. Input: the operational channels and their masks.
Health stack    L_H blocks. Input at step t = concat(monitoring and mixed channels with their masks,
                a linear projection of the context-stack output at t).
Heads           A binary head and a 19-class issue head. They read R only. R = mean of the health-stack output over the
                valid steps (PLAN D3). The heads never see a context-stack tensor, except through the health stack.

Inputs and outputs are those of models/vanilla.py (the dict of data.datasets.split_channels). `phase` is not used yet (P4C).

Stream mode (PLAN D1)
    state = model.init_state(batch)           zero state for a new flight
    out, state = model.step(row, state)       row: x_<group> (B, C), m_<group> (B, C) for one time step
    `out["h"]` is the health-stack output at that step. `out["R"]` is the running mean of h. The logits are from the running R.
    `model.run_stream(inputs)` loops `step` over a whole batch. P4E wraps this in models/streaming.py.
"""
from __future__ import annotations

import torch
from torch import nn

from models.registry import load_constants, register
from models.ssm_block import SSMBlock
from models.vanilla import GROUP_ORDER, N_ISSUE, A0, RMSNorm, resolve_backend

CONTEXT_GROUPS = ("operational",)
HEALTH_GROUPS = ("monitoring", "mixed")


class FleetState(nn.Module):
    def __init__(self, group_sizes, d_model=64, l_c=2, l_h=4, d_state=16, d_conv=4, expand=2, n_issue=N_ISSUE, backend="ref"):
        super().__init__()
        missing = [g for g in GROUP_ORDER if g not in group_sizes]
        if missing:
            raise KeyError(f"group_sizes lacks the groups {missing}")
        self.group_sizes = {g: int(group_sizes[g]) for g in GROUP_ORDER}
        self.backend = resolve_backend(backend)
        self.d_model = int(d_model)
        self.config = {
            "model": "A1", "group_sizes": dict(self.group_sizes), "d_model": self.d_model, "l_c": int(l_c), "l_h": int(l_h),
            "d_state": int(d_state), "d_conv": int(d_conv), "expand": int(expand), "n_issue": int(n_issue), "backend": self.backend,
            "context_raw_groups": list(CONTEXT_GROUPS), "health_raw_groups": list(HEALTH_GROUPS),
        }
        # G4A.2: the raw health-stack input has no operational channel.
        if set(self.config["health_raw_groups"]) & set(self.config["context_raw_groups"]):
            raise ValueError("an operational channel group is in the raw health-stack input")
        n_ctx_in = 2 * sum(self.group_sizes[g] for g in CONTEXT_GROUPS)
        n_health_raw = 2 * sum(self.group_sizes[g] for g in HEALTH_GROUPS)
        self.ctx_in = nn.Linear(n_ctx_in, self.d_model)
        self.ctx_blocks = nn.ModuleList([SSMBlock(self.d_model, d_state, d_conv, expand, self.backend) for _ in range(int(l_c))])
        self.ctx_norm = RMSNorm(self.d_model)
        self.ctx_proj = nn.Linear(self.d_model, self.d_model)
        self.health_in = nn.Linear(n_health_raw + self.d_model, self.d_model)
        self.health_blocks = nn.ModuleList([SSMBlock(self.d_model, d_state, d_conv, expand, self.backend) for _ in range(int(l_h))])
        self.health_norm = RMSNorm(self.d_model)
        self.binary_head = nn.Linear(self.d_model, 1)
        self.issue_head = nn.Linear(self.d_model, int(n_issue))

    # ------------------------------------------------------------------------------------------ inputs
    @staticmethod
    def _cat(inputs, groups):
        xs = [inputs[f"x_{g}"] for g in groups]
        ms = [inputs[f"m_{g}"] for g in groups]
        x = torch.cat(xs, dim=-1)
        return torch.cat([x, torch.cat(ms, dim=-1).to(x.dtype)], dim=-1)

    def context_input(self, inputs):
        return self._cat(inputs, CONTEXT_GROUPS)

    def health_raw_input(self, inputs):
        """The raw health-stack input. Monitoring and mixed channels with masks. No operational channel (G4A.2)."""
        return self._cat(inputs, HEALTH_GROUPS)

    # ------------------------------------------------------------------------------------------ parallel mode
    def encode(self, inputs):
        """(h, length_mask). h: (B, T, d), the health-stack output after its final norm."""
        c = self.ctx_in(self.context_input(inputs))
        for blk in self.ctx_blocks:
            c = blk(c)
        c = self.ctx_norm(c)
        h = self.health_in(torch.cat([self.health_raw_input(inputs), self.ctx_proj(c)], dim=-1))
        for blk in self.health_blocks:
            h = blk(h)
        return self.health_norm(h), inputs["length_mask"]

    pool = staticmethod(A0.pool)

    def _heads(self, r):
        r_head = r.to(self.binary_head.weight.dtype)
        return self.binary_head(r_head).squeeze(-1), self.issue_head(r_head)

    def forward(self, inputs):
        h, mask = self.encode(inputs)
        r = self.pool(h, mask)
        binary, issue = self._heads(r)
        return {"binary_logit": binary, "issue_logits": issue, "R": r}

    # ------------------------------------------------------------------------------------------ stream mode
    def init_state(self, batch, device=None):
        device = device or self.binary_head.weight.device
        return {
            "ctx": [b.init_state(batch, device) for b in self.ctx_blocks],
            "health": [b.init_state(batch, device) for b in self.health_blocks],
            "sum": torch.zeros(batch, self.d_model, device=device, dtype=torch.float32),
            "count": torch.zeros(batch, device=device, dtype=torch.float32),
        }

    def step(self, row, state, valid=None):
        """One time step. row: x_<group> and m_<group>, each (B, C). valid: bool (B,), None means all valid.

        Returns (out, new state). A step with valid False does not change the running sum and count."""
        rowt = {k: v.unsqueeze(1) for k, v in row.items()}
        c = self.ctx_in(self.context_input(rowt)).squeeze(1)
        ctx_states = []
        for blk, st in zip(self.ctx_blocks, state["ctx"]):
            c, st = blk.step(c, st)
            ctx_states.append(st)
        c = self.ctx_norm(c)
        h = self.health_in(torch.cat([self.health_raw_input(rowt).squeeze(1), self.ctx_proj(c)], dim=-1))
        health_states = []
        for blk, st in zip(self.health_blocks, state["health"]):
            h, st = blk.step(h, st)
            health_states.append(st)
        h = self.health_norm(h)
        w = torch.ones_like(state["count"]) if valid is None else valid.to(state["count"].dtype)
        total = state["sum"] + h.float() * w.unsqueeze(-1)
        count = state["count"] + w
        r = total / count.clamp(min=1.0).unsqueeze(-1)
        binary, issue = self._heads(r)
        new = {"ctx": ctx_states, "health": health_states, "sum": total, "count": count}
        return {"h": h, "R": r, "binary_logit": binary, "issue_logits": issue}, new

    def run_stream(self, inputs):
        """Step mode over a whole batch. Returns (h (B, T, d), the output dict of the last step with R over the valid steps)."""
        b, t = inputs["length_mask"].shape
        state = self.init_state(b, inputs["length_mask"].device)
        hs, out = [], None
        for i in range(t):
            row = {k: v[:, i] for k, v in inputs.items() if k.startswith(("x_", "m_"))}
            out, state = self.step(row, state, valid=inputs["length_mask"][:, i])
            hs.append(out["h"])
        return torch.stack(hs, dim=1), out

    @property
    def n_params(self):
        return sum(p.numel() for p in self.parameters())


@register("A1")
def _build_a1(group_sizes, backend):
    """A1 = two-stack only (PLAN P5.4). d_model 64 until P5 selects it."""
    arch = load_constants()["architecture"]
    return FleetState(
        group_sizes, d_model=arch["A0"]["d_model"], l_c=arch["L_C"], l_h=arch["L_H"], d_state=arch["D_STATE"],
        d_conv=arch["D_CONV"], expand=arch["EXPAND"], backend=backend,
    )
