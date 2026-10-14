"""P3.1. A0, the vanilla baseline model (PLAN 4.3: A0).

PLAN 4.3 fixes A0: one stack, 4 Mamba-1 blocks, d_model 64, lr 1e-3, all channels and masks, no SWA, no phase-delta.
Do not tune A0 (PLAN P3, CAUTION). The choices that PLAN leaves open are in DEC-25.

Input (a dict, the output of data.datasets.split_channels, PLAN P3.5)
    x_operational, x_monitoring, x_mixed   float (B, T, C_g)   z-scored values, no NaN
    m_operational, m_monitoring, m_mixed   bool  (B, T, C_g)   True where the raw value was missing
    length_mask                            bool  (B, T)        True on the valid steps
    phase, length                          not used by A0 (A0 has no phase-delta)

Output (a dict)
    binary_logit   float (B,)     before-maintenance logit
    issue_logits   float (B, 19)  logits of the 19 issue classes. Index = target_class - 1
    R              float (B, d)   the flight representation: mean of the final-norm output over the valid steps (PLAN D3)

Why right padding is safe
    The model is causal (causal convolution and a forward scan). A padded step never changes an earlier step.
    Only the pooling reads the length mask.

Mixer backends (same parameter names and shapes, so a state_dict loads into both)
    fused   mamba_ssm.Mamba. Needs CUDA.
    ref     RefMamba below. Pure PyTorch, built on models/scan_ref.py. Runs on CPU. Slow on long flights.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from models.scan_ref import selective_scan_parallel

GROUP_ORDER = ("operational", "monitoring", "mixed")  # the same order as data.datasets.GROUP_ORDER (a test checks it)
N_ISSUE = 19
BACKENDS = ("fused", "ref")


# ---------------------------------------------------------------------------------------------- blocks
class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


class RefMamba(nn.Module):
    """Pure-PyTorch Mamba-1 mixer. Parallel path only.

    Parameter names, shapes, and initialization are those of mamba_ssm.Mamba, so the same state_dict loads into both.
    Forward follows the slow path of mamba_ssm.Mamba: in_proj, causal depthwise convolution with SiLU, x_proj,
    dt_proj (without bias), selective scan with delta_bias and softplus, gate with silu(z), out_proj.
    """

    def __init__(
        self, d_model, d_state=16, d_conv=4, expand=2, dt_rank="auto", dt_min=0.001, dt_max=0.1, dt_init="random",
        dt_scale=1.0, dt_init_floor=1e-4, conv_bias=True, bias=False,
    ):
        super().__init__()
        self.d_model, self.d_state, self.d_conv = d_model, d_state, d_conv
        self.d_inner = int(expand * d_model)
        self.dt_rank = math.ceil(d_model / 16) if dt_rank == "auto" else int(dt_rank)
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=bias)
        self.conv1d = nn.Conv1d(
            self.d_inner, self.d_inner, kernel_size=d_conv, groups=self.d_inner, padding=d_conv - 1, bias=conv_bias
        )
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + d_state * 2, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        std = self.dt_rank**-0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(self.dt_proj.weight, std)
        elif dt_init == "random":
            nn.init.uniform_(self.dt_proj.weight, -std, std)
        else:
            raise NotImplementedError(dt_init)
        dt = torch.exp(torch.rand(self.d_inner) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))  # inverse of softplus
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)
        a = torch.arange(1, d_state + 1, dtype=torch.float32).unsqueeze(0).repeat(self.d_inner, 1)  # S4D-real: A_n = -(n+1)
        self.A_log = nn.Parameter(torch.log(a))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=bias)

    def forward(self, x):
        _, length, _ = x.shape
        xz = self.in_proj(x).transpose(1, 2)  # (b, 2 d_inner, L)
        xi, z = xz.chunk(2, dim=1)
        xi = F.silu(self.conv1d(xi)[..., :length])
        x_dbl = self.x_proj(xi.transpose(1, 2))  # (b, L, dt_rank + 2 N)
        dt, bmat, cmat = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = F.linear(dt, self.dt_proj.weight).transpose(1, 2)  # no bias here. The bias is delta_bias below.
        bmat = bmat.transpose(1, 2).contiguous()
        cmat = cmat.transpose(1, 2).contiguous()
        a = -torch.exp(self.A_log.float())
        y = selective_scan_parallel(
            xi, dt, a, bmat, cmat, D=self.D.float(), z=z, delta_bias=self.dt_proj.bias.float(), delta_softplus=True
        )
        return self.out_proj(y.transpose(1, 2))


def fused_available():
    """True when mamba_ssm imports and CUDA is available."""
    try:
        import mamba_ssm  # noqa: F401
    except Exception:
        return False
    return torch.cuda.is_available()


def resolve_backend(backend):
    """'auto' -> 'fused' when mamba_ssm imports and CUDA is available, else 'ref'. 'fused' and 'ref' stay as given."""
    if backend == "auto":
        return "fused" if fused_available() else "ref"
    if backend not in BACKENDS:
        raise ValueError(f"backend must be 'auto' or one of {BACKENDS}, not {backend!r}")
    return backend


def make_mixer(backend, d_model, d_state, d_conv, expand):
    backend = resolve_backend(backend)
    if backend == "ref":
        return RefMamba(d_model, d_state=d_state, d_conv=d_conv, expand=expand)
    try:
        from mamba_ssm import Mamba
    except Exception as e:  # pragma: no cover. Only without mamba_ssm.
        raise RuntimeError("backend 'fused' needs mamba_ssm and CUDA. Use backend 'ref' or 'auto'.") from e
    return Mamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)


class MambaBlock(nn.Module):
    """Pre-norm residual block: x + mixer(RMSNorm(x))."""

    def __init__(self, d_model, d_state, d_conv, expand, backend):
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.mixer = make_mixer(backend, d_model, d_state, d_conv, expand)

    def forward(self, x):
        return x + self.mixer(self.norm(x))


# ---------------------------------------------------------------------------------------------- A0
class A0(nn.Module):
    def __init__(self, group_sizes, d_model=64, n_blocks=4, d_state=16, d_conv=4, expand=2, n_issue=N_ISSUE, backend="ref"):
        super().__init__()
        missing = [g for g in GROUP_ORDER if g not in group_sizes]
        if missing:
            raise KeyError(f"group_sizes lacks the groups {missing}")
        self.group_sizes = {g: int(group_sizes[g]) for g in GROUP_ORDER}
        self.backend = resolve_backend(backend)
        self.d_model = int(d_model)
        self.config = {
            "model": "A0", "group_sizes": dict(self.group_sizes), "d_model": self.d_model, "n_blocks": int(n_blocks),
            "d_state": int(d_state), "d_conv": int(d_conv), "expand": int(expand), "n_issue": int(n_issue),
            "backend": self.backend,
        }
        n_in = 2 * sum(self.group_sizes.values())  # values and masks
        self.in_proj = nn.Linear(n_in, self.d_model)
        self.blocks = nn.ModuleList(
            [MambaBlock(self.d_model, d_state, d_conv, expand, self.backend) for _ in range(int(n_blocks))]
        )
        self.norm_f = RMSNorm(self.d_model)
        self.binary_head = nn.Linear(self.d_model, 1)
        self.issue_head = nn.Linear(self.d_model, int(n_issue))

    def build_input(self, inputs):
        """Values and masks of all groups, concatenated on the last axis: (B, T, 2 * C)."""
        xs = [inputs[f"x_{g}"] for g in GROUP_ORDER]
        ms = [inputs[f"m_{g}"] for g in GROUP_ORDER]
        x = torch.cat(xs, dim=-1)
        return torch.cat([x, torch.cat(ms, dim=-1).to(x.dtype)], dim=-1)

    def encode(self, inputs):
        """(h, length_mask). h: (B, T, d). The output of the final norm at every step."""
        h = self.in_proj(self.build_input(inputs))
        for blk in self.blocks:
            h = blk(h)
        return self.norm_f(h), inputs["length_mask"]

    @staticmethod
    def pool(h, length_mask):
        """R: mean over the valid steps, in float32. A flight with no valid step gives zeros."""
        m = length_mask.to(torch.float32).unsqueeze(-1)
        return (h.float() * m).sum(1) / m.sum(1).clamp(min=1.0)

    def forward(self, inputs):
        h, mask = self.encode(inputs)
        r = self.pool(h, mask)
        r_head = r.to(self.binary_head.weight.dtype)  # under autocast the head casts it again
        return {
            "binary_logit": self.binary_head(r_head).squeeze(-1),
            "issue_logits": self.issue_head(r_head),
            "R": r,
        }

    @property
    def n_params(self):
        return sum(p.numel() for p in self.parameters())
