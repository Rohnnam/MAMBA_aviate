"""P4. The SSM block wrapper: a Mamba-1 block with a parallel path and a step path.

The parallel path is `MambaBlock.forward` of models/vanilla.py (the fused mixer on GPU, the reference mixer on CPU).
The step path works on one time step. It uses the parameters of the mixer and `selective_scan_step` of models/scan_ref.py.
It works for both mixers because both have the same parameter names (mamba_ssm.Mamba and RefMamba).

State of one block (a dict)
    conv  (B, d_inner, d_conv - 1)  the last d_conv - 1 inputs of the causal convolution. The oldest input is first.
    ssm   (B, d_inner, d_state)     float32. The recurrent state.
A new state is zero (PLAN D1, D20).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from models.scan_ref import selective_scan_step
from models.vanilla import MambaBlock


def mamba1_init_state(mixer, batch, device=None, dtype=torch.float32):
    d_inner = mixer.in_proj.out_features // 2
    d_conv = mixer.conv1d.kernel_size[0]
    d_state = mixer.A_log.shape[1]
    device = device or mixer.in_proj.weight.device
    return {
        "conv": torch.zeros(batch, d_inner, d_conv - 1, device=device, dtype=dtype),
        "ssm": torch.zeros(batch, d_inner, d_state, device=device, dtype=torch.float32),
    }


def mamba1_step(mixer, x_t, state):
    """x_t: (B, d_model). Returns (y_t (B, d_model), new state). The input state is not changed."""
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
    a = -torch.exp(mixer.A_log.float())
    y, ssm = selective_scan_step(
        state["ssm"], xi, dt, a, bmat, cmat, D=mixer.D.float(), z=z, delta_bias=mixer.dt_proj.bias.float(), delta_softplus=True
    )
    out = mixer.out_proj(y)
    return out, {"conv": window[..., 1:], "ssm": ssm}


class SSMBlock(MambaBlock):
    """MambaBlock (pre-norm residual) with a step path."""

    def init_state(self, batch, device=None, dtype=torch.float32):
        return mamba1_init_state(self.mixer, batch, device, dtype)

    def step(self, x_t, state):
        y, new = mamba1_step(self.mixer, self.norm(x_t), state)
        return x_t + y, new
