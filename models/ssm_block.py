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
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from models.scan_ref import selective_scan_parallel, selective_scan_step
from models.vanilla import MambaBlock, RMSNorm, RefMamba, make_mixer, resolve_backend

N_PHASES = 6  # phase ids 0..5 (data/phases.py: taxi, takeoff, climb, cruise, descent, approach/landing)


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


class SSMBlock(MambaBlock):
    """MambaBlock (pre-norm residual) with a step path. n_phases > 0: phase-conditioned delta (forward and step take the phase)."""

    def __init__(self, d_model, d_state, d_conv, expand, backend, n_phases=0):
        if n_phases:
            nn.Module.__init__(self)
            self.norm = RMSNorm(d_model)
            self.mixer = make_phase_mixer(backend, d_model, d_state, d_conv, expand, n_phases)
        else:
            super().__init__(d_model, d_state, d_conv, expand, backend)
        self.n_phases = int(n_phases)

    def forward(self, x, phase=None):
        if self.n_phases:
            return x + self.mixer(self.norm(x), phase)
        return x + self.mixer(self.norm(x))

    def init_state(self, batch, device=None, dtype=torch.float32):
        return mamba1_init_state(self.mixer, batch, device, dtype)

    def step(self, x_t, state, phase=None):
        y, new = mamba1_step(self.mixer, self.norm(x_t), state, phase if self.n_phases else None)
        return x_t + y, new
