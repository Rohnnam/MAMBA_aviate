"""P4. The SSM block wrapper: a Mamba-1 block with a parallel path and a step path, and optional phase-conditioned delta (P4C).

The parallel path is `MambaBlock.forward` of models/vanilla.py (the fused mixer on GPU, the reference mixer on CPU).
The step path works on one time step. It uses the parameters of the mixer and `selective_scan_step` of models/scan_ref.py.
It works for both mixers because both have the same parameter names (mamba_ssm.Mamba and RefMamba).

State of one block (a dict)
    conv  (B, d_inner, d_conv - 1)  the last d_conv - 1 inputs of the causal convolution. The oldest input is first.
    ssm   (B, d_inner, d_state)     float32. The recurrent state.
A new state is zero (PLAN D1, D20).

Phase-conditioned delta (PLAN P4C, CONTEXT 5.4)
    n_phases > 0 gives the mixer a learned table dt_phase (n_phases, d_inner), initialized to zero. At step t its row p_t is added to the
    delta pre-activation, before the bias and the softplus:  delta_t = softplus(W_dt x_t + b_dt + e_{p_t}).  The parallel path and the step path
    add the same bias. p_t is the phase of step t (computed causally by data/phases.py). With dt_phase = 0 the block equals the block without phase.
    Fused backend: the fused fast path (mamba_inner_fn) computes delta inside one kernel, so there is no place for the bias. With a phase input the
    mixer uses the other path of mamba_ssm.Mamba.forward (causal_conv1d_fn, x_proj, selective_scan_fn with an explicit delta). This is the code of
    mamba_ssm 2.3.2 plus one addition. Without a phase input it calls the original forward.
    Ref backend: RefMambaPhase, the same change on RefMamba.

Mamba-2 option (PLAN P4D, CONTEXT 5.2)
    `ssm="mamba2"` replaces the Mamba-1 mixer by a Mamba-2 (SSD) mixer: a scalar A per head, a larger state. Same block (pre-norm residual), same two
    paths, same state keys. The size of e_p is the number of heads (P4D.2): one number per head and phase, because delta is one number per head.
    Sizes (DEC-35): headdim MAMBA2_HEADDIM = 16, state size MAMBA2_D_STATE = 64. With d_model 64 and expand 2 that is 8 heads, with d_model 128 it is 16 heads.
    Parallel path   fused: mamba_ssm.Mamba2 (its fast fused kernel when there is no phase input). With a phase input: Mamba2Phase, the branch of
                    Mamba2.forward (2.3.2) without the fused kernel (causal_conv1d_fn, mamba_chunk_scan_combined, RMSNormGated), plus e_p added to dt
                    before the kernel. The kernel adds dt_bias and the softplus itself. ref: RefMamba2 on ssd_scan_parallel of models/scan_ref.py.
    Step path       `mamba2_step`, for both backends: ssd_scan_step of models/scan_ref.py and the parameters of the mixer (the same names in both).
    State of one block: conv (B, conv_dim, d_conv - 1), ssm (B, nheads, headdim, d_state) float32. conv_dim = d_ssm + 2 * ngroups * d_state.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from models.scan_ref import selective_scan_parallel, selective_scan_step, ssd_scan_parallel, ssd_scan_step
from models.vanilla import MambaBlock, RMSNorm, RefMamba, make_mixer, resolve_backend

N_PHASES = 6  # phase ids 0..5 (data/phases.py: taxi, takeoff, climb, cruise, descent, approach/landing)
SSM_VARIANTS = ("mamba1", "mamba2")
MAMBA2_HEADDIM = 16  # DEC-35. 8 heads at d_model 64, 16 heads at d_model 128 (expand 2).
MAMBA2_D_STATE = 64  # DEC-35. "larger state" than Mamba-1's 16 (CONTEXT 5.2).


def mamba1_init_state(mixer, batch, device=None, dtype=torch.float32):
    d_inner = mixer.in_proj.out_features // 2
    d_conv = mixer.conv1d.kernel_size[0]
    d_state = mixer.A_log.shape[1]
    device = device or mixer.in_proj.weight.device
    return {
        "conv": torch.zeros(batch, d_inner, d_conv - 1, device=device, dtype=dtype),
        "ssm": torch.zeros(batch, d_inner, d_state, device=device, dtype=torch.float32),
    }


def mamba1_step(mixer, x_t, state, phase=None):
    """x_t: (B, d_model). phase: (B,) long or None. Returns (y_t (B, d_model), new state). The input state is not changed."""
    d_inner = mixer.in_proj.out_features // 2
    d_state = mixer.A_log.shape[1]
    dt_rank = mixer.x_proj.out_features - 2 * d_state
    xz = mixer.in_proj(x_t)
    xi, z = xz.chunk(2, dim=-1)
    window = torch.cat([state["conv"].to(xi.dtype), xi.unsqueeze(-1)], dim=-1)  # (B, d_inner, d_conv)
    conv = (window * mixer.conv1d.weight.squeeze(1).to(xi.dtype)).sum(-1)
    if mixer.conv1d.bias is not None:
        conv = conv + mixer.conv1d.bias.to(xi.dtype)
    xi = F.silu(conv)
    x_dbl = mixer.x_proj(xi)
    dt, bmat, cmat = torch.split(x_dbl, [dt_rank, d_state, d_state], dim=-1)
    dt = F.linear(dt, mixer.dt_proj.weight)  # no bias here. The bias is delta_bias below.
    if phase is not None and hasattr(mixer, "dt_phase"):
        dt = dt + mixer.dt_phase[phase].to(dt.dtype)  # e_{p_t}, before the bias and the softplus
    a = -torch.exp(mixer.A_log.float())
    y, ssm = selective_scan_step(
        state["ssm"], xi, dt, a, bmat, cmat, D=mixer.D.float(), z=z, delta_bias=mixer.dt_proj.bias.float(), delta_softplus=True
    )
    out = mixer.out_proj(y)
    return out, {"conv": window[..., 1:], "ssm": ssm}


class RefMambaPhase(RefMamba):
    """RefMamba with the phase bias e_p on the delta pre-activation. forward(x, phase): phase (B, T) long, or None (no bias)."""

    def __init__(self, *a, n_phases=N_PHASES, **k):
        super().__init__(*a, **k)
        self.n_phases = int(n_phases)
        self.dt_phase = nn.Parameter(torch.zeros(self.n_phases, self.d_inner))

    def forward(self, x, phase=None):
        _, length, _ = x.shape
        xz = self.in_proj(x).transpose(1, 2)
        xi, z = xz.chunk(2, dim=1)
        xi = F.silu(self.conv1d(xi)[..., :length])
        x_dbl = self.x_proj(xi.transpose(1, 2))
        dt, bmat, cmat = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = F.linear(dt, self.dt_proj.weight)  # (b, L, d_inner)
        if phase is not None:
            dt = dt + self.dt_phase[phase].to(dt.dtype)
        dt = dt.transpose(1, 2)
        bmat = bmat.transpose(1, 2).contiguous()
        cmat = cmat.transpose(1, 2).contiguous()
        a = -torch.exp(self.A_log.float())
        y = selective_scan_parallel(
            xi, dt, a, bmat, cmat, D=self.D.float(), z=z, delta_bias=self.dt_proj.bias.float(), delta_softplus=True
        )
        return self.out_proj(y.transpose(1, 2))


_FUSED_PHASE = []


def fused_phase_class():
    """mamba_ssm.Mamba with the phase bias. Built on first use, because mamba_ssm may not be installed."""
    if _FUSED_PHASE:
        return _FUSED_PHASE[0]
    from einops import rearrange
    from mamba_ssm import Mamba
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn

    try:
        from causal_conv1d import causal_conv1d_fn
    except ImportError:  # pragma: no cover
        causal_conv1d_fn = None

    class MambaPhase(Mamba):
        def __init__(self, *a, n_phases=N_PHASES, **k):
            super().__init__(*a, **k)
            self.n_phases = int(n_phases)
            self.dt_phase = nn.Parameter(torch.zeros(self.n_phases, self.d_inner, device=self.in_proj.weight.device))

        def forward(self, hidden_states, phase=None, inference_params=None):
            if phase is None:
                return super().forward(hidden_states, inference_params=inference_params)
            assert inference_params is None, "use the step path of models/ssm_block.py for streaming"
            batch, seqlen, dim = hidden_states.shape
            # The code of mamba_ssm.Mamba.forward (2.3.2), the branch without the fused inner function, plus the phase bias.
            xz = rearrange(self.in_proj.weight @ rearrange(hidden_states, "b l d -> d (b l)"), "d (b l) -> b d l", l=seqlen)
            if self.in_proj.bias is not None:
                xz = xz + rearrange(self.in_proj.bias.to(dtype=xz.dtype), "d -> d 1")
            A = -torch.exp(self.A_log.float())
            x, z = xz.chunk(2, dim=1)
            if causal_conv1d_fn is None:
                x = self.act(self.conv1d(x)[..., :seqlen])
            else:
                x = causal_conv1d_fn(x=x, weight=rearrange(self.conv1d.weight, "d 1 w -> d w"), bias=self.conv1d.bias, activation=self.activation)
            x_dbl = self.x_proj(rearrange(x, "b d l -> (b l) d"))
            dt, B, C = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
            dt = self.dt_proj.weight @ dt.t()
            dt = rearrange(dt, "d (b l) -> b d l", l=seqlen)
            dt = dt + self.dt_phase[phase].transpose(1, 2).to(dt.dtype)  # e_{p_t}: before delta_bias and the softplus (inside the kernel)
            B = rearrange(B, "(b l) dstate -> b dstate l", l=seqlen).contiguous()
            C = rearrange(C, "(b l) dstate -> b dstate l", l=seqlen).contiguous()
            y = selective_scan_fn(x, dt, A, B, C, self.D.float(), z=z, delta_bias=self.dt_proj.bias.float(), delta_softplus=True, return_last_state=False)
            return self.out_proj(rearrange(y, "b d l -> b l d"))

    _FUSED_PHASE.append(MambaPhase)
    return MambaPhase


def make_phase_mixer(backend, d_model, d_state, d_conv, expand, n_phases=N_PHASES):
    backend = resolve_backend(backend)
    if backend == "ref":
        return RefMambaPhase(d_model, d_state=d_state, d_conv=d_conv, expand=expand, n_phases=n_phases)
    return fused_phase_class()(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand, n_phases=n_phases)


# ---------------------------------------------------------------------------------------------- Mamba-2
def gated_rmsnorm(y, z, weight, eps, groups=1):
    """RMSNormGated of mamba_ssm with norm_before_gate=False: normalize y * silu(z), then scale by weight. In float32, returns y.dtype."""
    dtype = y.dtype
    x = y.float() * F.silu(z.float())
    shape = x.shape
    xg = x.reshape(*shape[:-1], groups, shape[-1] // groups)
    xg = xg * torch.rsqrt(xg.pow(2).mean(-1, keepdim=True) + eps)
    return (xg.reshape(shape) * weight.float()).to(dtype)


class RefRMSNormGated(nn.Module):
    def __init__(self, d, eps=1e-5, groups=1):
        super().__init__()
        self.eps, self.groups = eps, int(groups)
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, y, z):
        return gated_rmsnorm(y, z, self.weight, self.eps, self.groups)


class RefMamba2(nn.Module):
    """Pure-PyTorch Mamba-2 mixer (parallel path), built on ssd_scan_parallel. Same parameter names, shapes and initialization order as
    mamba_ssm.Mamba2 (so the same seed gives the same weights and one state_dict loads into both). Only what the project uses: ngroups as given,
    D without headdim, RMSNormGated after the scan, no bias, d_ssm = d_inner. n_phases > 0 adds dt_phase (n_phases, nheads), zeros."""

    def __init__(self, d_model, d_state=MAMBA2_D_STATE, d_conv=4, expand=2, headdim=MAMBA2_HEADDIM, ngroups=1, A_init_range=(1, 16),
                 dt_min=0.001, dt_max=0.1, dt_init_floor=1e-4, conv_bias=True, bias=False, chunk_size=64, n_phases=0):
        super().__init__()
        self.d_model, self.d_state, self.d_conv, self.expand = d_model, d_state, d_conv, expand
        self.d_inner = expand * d_model
        self.d_ssm = self.d_inner
        self.headdim, self.ngroups, self.chunk_size = headdim, ngroups, chunk_size
        if self.d_ssm % headdim:
            raise ValueError(f"d_inner {self.d_ssm} is not divisible by headdim {headdim}")
        self.nheads = self.d_ssm // headdim
        d_in_proj = 2 * self.d_inner + 2 * ngroups * d_state + self.nheads  # order: z, x, B, C, dt
        self.in_proj = nn.Linear(d_model, d_in_proj, bias=bias)
        conv_dim = self.d_ssm + 2 * ngroups * d_state
        self.conv1d = nn.Conv1d(conv_dim, conv_dim, kernel_size=d_conv, groups=conv_dim, padding=d_conv - 1, bias=conv_bias)
        dt = torch.exp(torch.rand(self.nheads) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)).clamp(min=dt_init_floor)
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))  # inverse of softplus
        a = torch.empty(self.nheads, dtype=torch.float32).uniform_(*A_init_range)
        self.A_log = nn.Parameter(torch.log(a))
        self.D = nn.Parameter(torch.ones(self.nheads))
        self.norm = RefRMSNormGated(self.d_ssm, eps=1e-5, groups=ngroups)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=bias)
        self.n_phases = int(n_phases)
        if self.n_phases:
            self.dt_phase = nn.Parameter(torch.zeros(self.n_phases, self.nheads))

    def forward(self, u, phase=None):
        _, length, _ = u.shape
        gn = self.ngroups * self.d_state
        z, xbc, dt = torch.split(self.in_proj(u), [self.d_ssm, self.d_ssm + 2 * gn, self.nheads], dim=-1)
        xbc = F.silu(self.conv1d(xbc.transpose(1, 2))[..., :length]).transpose(1, 2)
        x, bmat, cmat = torch.split(xbc, [self.d_ssm, gn, gn], dim=-1)
        if phase is not None and self.n_phases:
            dt = dt + self.dt_phase[phase].to(dt.dtype)  # e_{p_t}: before dt_bias and the softplus
        b = u.shape[0]
        y = ssd_scan_parallel(
            x.reshape(b, length, self.nheads, self.headdim), dt, -torch.exp(self.A_log.float()),
            bmat.reshape(b, length, self.ngroups, self.d_state), cmat.reshape(b, length, self.ngroups, self.d_state),
            chunk_size=self.chunk_size, D=self.D.float(), z=None, dt_bias=self.dt_bias.float(), dt_softplus=True,
        )
        return self.out_proj(self.norm(y.reshape(b, length, self.d_ssm), z))


def mamba2_init_state(mixer, batch, device=None, dtype=torch.float32):
    device = device or mixer.in_proj.weight.device
    d_conv = mixer.conv1d.kernel_size[0]
    return {
        "conv": torch.zeros(batch, mixer.conv1d.weight.shape[0], d_conv - 1, device=device, dtype=dtype),
        "ssm": torch.zeros(batch, mixer.nheads, mixer.headdim, mixer.d_state, device=device, dtype=torch.float32),
    }


def mamba2_step(mixer, x_t, state, phase=None):
    """x_t: (B, d_model). phase: (B,) long or None. Returns (y_t (B, d_model), new state). The input state is not changed.
    The same parameters and the same arithmetic as the parallel path, one step."""
    b = x_t.shape[0]
    gn = mixer.ngroups * mixer.d_state
    z, xbc, dt = torch.split(mixer.in_proj(x_t), [mixer.d_ssm, mixer.d_ssm + 2 * gn, mixer.nheads], dim=-1)
    window = torch.cat([state["conv"].to(xbc.dtype), xbc.unsqueeze(-1)], dim=-1)  # (B, conv_dim, d_conv)
    conv = (window * mixer.conv1d.weight.squeeze(1).to(xbc.dtype)).sum(-1)
    if mixer.conv1d.bias is not None:
        conv = conv + mixer.conv1d.bias.to(xbc.dtype)
    xbc = F.silu(conv)
    x, bmat, cmat = torch.split(xbc, [mixer.d_ssm, gn, gn], dim=-1)
    if phase is not None and hasattr(mixer, "dt_phase"):
        dt = dt + mixer.dt_phase[phase].to(dt.dtype)  # e_{p_t}, before dt_bias and the softplus
    y, ssm = ssd_scan_step(
        state["ssm"], x.reshape(b, mixer.nheads, mixer.headdim), dt, -torch.exp(mixer.A_log.float()),
        bmat.reshape(b, mixer.ngroups, mixer.d_state), cmat.reshape(b, mixer.ngroups, mixer.d_state),
        D=mixer.D.float(), z=None, dt_bias=mixer.dt_bias.float(), dt_softplus=True,
    )
    y = gated_rmsnorm(y.reshape(b, mixer.d_ssm), z, mixer.norm.weight, mixer.norm.eps, mixer.ngroups)
    return mixer.out_proj(y), {"conv": window[..., 1:], "ssm": ssm}


_FUSED_PHASE2 = []


def fused_mamba2_phase_class():
    """mamba_ssm.Mamba2 with the phase bias. Built on first use, because mamba_ssm may not be installed."""
    if _FUSED_PHASE2:
        return _FUSED_PHASE2[0]
    from einops import rearrange
    from mamba_ssm.modules.mamba2 import Mamba2
    from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined

    try:
        from causal_conv1d import causal_conv1d_fn
    except ImportError:  # pragma: no cover
        causal_conv1d_fn = None

    class Mamba2Phase(Mamba2):
        def __init__(self, *a, n_phases=N_PHASES, **k):
            super().__init__(*a, **k)
            assert self.d_ssm == self.d_inner and self.process_group is None and not self.D_has_hdim and self.rmsnorm
            self.n_phases = int(n_phases)
            self.dt_phase = nn.Parameter(torch.zeros(self.n_phases, self.nheads, device=self.in_proj.weight.device))

        def forward(self, u, phase=None, **kw):
            if phase is None:
                return super().forward(u, **kw)
            assert not kw, "use the step path of models/ssm_block.py for streaming"
            # The code of mamba_ssm.Mamba2.forward (2.3.2), the branch without the fused kernel (d_mlp = 0), plus the phase bias.
            gn = self.ngroups * self.d_state
            zxbcdt = self.in_proj(u)
            A = -torch.exp(self.A_log.float())
            z, xBC, dt = torch.split(zxbcdt, [self.d_ssm, self.d_ssm + 2 * gn, self.nheads], dim=-1)
            if causal_conv1d_fn is None:
                xBC = self.act(self.conv1d(xBC.transpose(1, 2)).transpose(1, 2)[:, : -(self.d_conv - 1)])
            else:
                xBC = causal_conv1d_fn(
                    xBC.transpose(1, 2), rearrange(self.conv1d.weight, "d 1 w -> d w"), bias=self.conv1d.bias, activation=self.activation
                ).transpose(1, 2)
            x, B, C = torch.split(xBC, [self.d_ssm, gn, gn], dim=-1)
            dt = dt + self.dt_phase[phase].to(dt.dtype)  # e_{p_t}: before dt_bias and the softplus (inside the kernel)
            y = mamba_chunk_scan_combined(
                rearrange(x, "b l (h p) -> b l h p", p=self.headdim), dt, A,
                rearrange(B, "b l (g n) -> b l g n", g=self.ngroups), rearrange(C, "b l (g n) -> b l g n", g=self.ngroups),
                chunk_size=self.chunk_size, D=self.D, z=None, dt_bias=self.dt_bias, dt_softplus=True,
            )
            y = self.norm(rearrange(y, "b l h p -> b l (h p)"), z)
            return self.out_proj(y)

    _FUSED_PHASE2.append(Mamba2Phase)
    return Mamba2Phase


def make_mamba2_mixer(backend, d_model, d_state, d_conv, expand, headdim=MAMBA2_HEADDIM, n_phases=0):
    backend = resolve_backend(backend)
    if backend == "ref":
        return RefMamba2(d_model, d_state=d_state, d_conv=d_conv, expand=expand, headdim=headdim, n_phases=n_phases)
    if n_phases:
        return fused_mamba2_phase_class()(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand, headdim=headdim, n_phases=n_phases)
    try:
        from mamba_ssm.modules.mamba2 import Mamba2
    except Exception as e:  # pragma: no cover. Only without mamba_ssm.
        raise RuntimeError("backend 'fused' needs mamba_ssm and CUDA. Use backend 'ref' or 'auto'.") from e
    return Mamba2(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand, headdim=headdim)


class SSMBlock(MambaBlock):
    """MambaBlock (pre-norm residual) with a step path. n_phases > 0: phase-conditioned delta (forward and step take the phase).
    ssm "mamba1" (default) or "mamba2" (P4D). For mamba2, d_state and headdim are those of the Mamba-2 mixer."""

    def __init__(self, d_model, d_state, d_conv, expand, backend, n_phases=0, ssm="mamba1", headdim=MAMBA2_HEADDIM):
        if ssm not in SSM_VARIANTS:
            raise ValueError(f"ssm must be one of {SSM_VARIANTS}, not {ssm!r}")
        if ssm == "mamba2":
            nn.Module.__init__(self)
            self.norm = RMSNorm(d_model)
            self.mixer = make_mamba2_mixer(backend, d_model, d_state, d_conv, expand, headdim, n_phases)
        elif n_phases:
            nn.Module.__init__(self)
            self.norm = RMSNorm(d_model)
            self.mixer = make_phase_mixer(backend, d_model, d_state, d_conv, expand, n_phases)
        else:
            super().__init__(d_model, d_state, d_conv, expand, backend)
        self.n_phases = int(n_phases)
        self.ssm = ssm

    def forward(self, x, phase=None):
        if self.n_phases:
            return x + self.mixer(self.norm(x), phase)
        return x + self.mixer(self.norm(x))

    def init_state(self, batch, device=None, dtype=torch.float32):
        init = mamba2_init_state if self.ssm == "mamba2" else mamba1_init_state
        return init(self.mixer, batch, device, dtype)

    def step(self, x_t, state, phase=None):
        step = mamba2_step if self.ssm == "mamba2" else mamba1_step
        y, new = step(self.mixer, self.norm(x_t), state, phase if self.n_phases else None)
        return x_t + y, new
