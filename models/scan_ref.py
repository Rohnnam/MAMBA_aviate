"""Pure-PyTorch selective scan (PLAN P0.9).

Two scan families. Each has a parallel path (whole sequence) and a step path (one time step).

    mamba1  diagonal A, shape (D, N)        selective_scan_parallel / selective_scan_step
    mamba2  scalar A per head, shape (H,)   ssd_scan_parallel / ssd_scan_step

The argument layout follows mamba_ssm, so outputs compare directly (gate G0.2):

    selective_scan_parallel  <->  mamba_ssm.ops.selective_scan_interface.selective_scan_fn
    ssd_scan_parallel        <->  mamba_ssm.ops.triton.ssd_combined.mamba_chunk_scan_combined

Recurrence for mamba1, for each channel d and state index n:

    h_t = exp(delta_t * A) * h_(t-1) + delta_t * B_t * u_t
    y_t = sum_n C_t[n] * h_t[n]  (+ D * u_t), then y_t * silu(z_t) when z is given

Recurrence for mamba2, for each head h (state h_t has shape P x N):

    h_t = exp(dt_t * A) * h_(t-1) + (dt_t * x_t) outer B_t
    y_t = h_t C_t  (+ D * x_t), then y_t * silu(z_t) when z is given

All arithmetic runs in float32. Outputs have the dtype of the input. States are float32.
The step path never changes its input state in place. It returns a new state.
"""

import math

import torch
import torch.nn.functional as F

__all__ = [
    "selective_scan_parallel",
    "selective_scan_step",
    "ssd_scan_parallel",
    "ssd_scan_step",
]


# ---------------------------------------------------------------------------
# mamba1: diagonal A
# ---------------------------------------------------------------------------


def _channel_state_seq(X, dim):
    """B or C for a whole sequence -> shape (batch, dim or 1, L, N).

    X has shape (batch, N, L) or (batch, G, N, L). With G groups, channel d uses
    group d // (dim // G), the same order as mamba_ssm.
    """
    if X.dim() == 3:
        return X.permute(0, 2, 1).unsqueeze(1)
    if X.dim() == 4:
        groups = X.shape[1]
        if dim % groups != 0:
            raise ValueError(f"dim {dim} is not a multiple of the number of groups {groups}")
        return X.repeat_interleave(dim // groups, dim=1).permute(0, 1, 3, 2)
    raise ValueError("B and C must have shape (batch, N, L) or (batch, G, N, L)")


def _channel_state_step(X, dim):
    """B or C for one step -> shape (batch, dim or 1, N). X is (batch, N) or (batch, G, N)."""
    if X.dim() == 2:
        return X.unsqueeze(1)
    if X.dim() == 3:
        groups = X.shape[1]
        if dim % groups != 0:
            raise ValueError(f"dim {dim} is not a multiple of the number of groups {groups}")
        return X.repeat_interleave(dim // groups, dim=1)
    raise ValueError("B and C must have shape (batch, N) or (batch, G, N)")


def _chunked_diag_scan(a, b, chunk=None):
    """Solve h_t = a_t * h_(t-1) + b_t with h_(-1) = 0 along dim 2.

    a, b: (batch, dim, L, N). Returns (h, last) with h: (batch, dim, L, N) and
    last: (batch, dim, N), the state after the final step.

    The sequence is cut into chunks of length Q. Step 1 scans all chunks together,
    each from a zero state (Q loop steps). Step 2 passes the state from chunk to chunk
    (L/Q loop steps). Step 3 adds the carried state, scaled by the running product of a.
    Every factor is a product of values in (0, 1], so nothing overflows.
    """
    bsz, dim, L, n = a.shape
    Q = chunk if chunk is not None else max(1, math.isqrt(L))
    Q = max(1, min(Q, L))
    pad = (-L) % Q
    if pad:
        # Padded steps use a = 1 and b = 0. They leave the state unchanged.
        a = F.pad(a, (0, 0, 0, pad), value=1.0)
        b = F.pad(b, (0, 0, 0, pad), value=0.0)
    nc = (L + pad) // Q
    a = a.reshape(bsz, dim, nc, Q, n)
    b = b.reshape(bsz, dim, nc, Q, n)

    h = torch.zeros_like(b[:, :, :, 0])
    p = torch.ones_like(a[:, :, :, 0])
    hs, ps = [], []
    for j in range(Q):
        aj = a[:, :, :, j]
        h = aj * h + b[:, :, :, j]
        p = aj * p
        hs.append(h)
        ps.append(p)
    h_loc = torch.stack(hs, dim=3)  # (bsz, dim, nc, Q, n): state inside chunk, zero start
    p_loc = torch.stack(ps, dim=3)  # (bsz, dim, nc, Q, n): running product of a inside chunk

    carry = torch.zeros_like(h_loc[:, :, 0, 0])
    starts = []
    for k in range(nc):
        starts.append(carry)
        carry = p_loc[:, :, k, -1] * carry + h_loc[:, :, k, -1]
    starts = torch.stack(starts, dim=2)  # (bsz, dim, nc, n): state at the start of each chunk

    h_full = h_loc + p_loc * starts.unsqueeze(3)
    h_full = h_full.reshape(bsz, dim, nc * Q, n)[:, :, :L]
    return h_full, carry


def selective_scan_parallel(
    u,
    delta,
    A,
    B,
    C,
    D=None,
    z=None,
    delta_bias=None,
    delta_softplus=False,
    return_last_state=False,
    chunk=None,
):
    """Mamba-1 selective scan over a whole sequence.

    u, delta: (batch, dim, L)       A: (dim, N)
    B, C: (batch, N, L) or (batch, G, N, L)
    D: (dim,)   z: (batch, dim, L)   delta_bias: (dim,)
    Returns y: (batch, dim, L), and the last state (batch, dim, N) when return_last_state is true.
    chunk sets the chunk length of the scan. The default is the integer square root of L.
    """
    in_dtype = u.dtype
    u = u.float()
    delta = delta.float()
    A = A.float()
    bsz, dim, _ = u.shape
    if delta_bias is not None:
        delta = delta + delta_bias.float()[None, :, None]
    if delta_softplus:
        delta = F.softplus(delta)
    Bm = _channel_state_seq(B.float(), dim)
    Cm = _channel_state_seq(C.float(), dim)

    a = torch.exp(delta.unsqueeze(-1) * A[None, :, None, :])  # (bsz, dim, L, N)
    b = (delta * u).unsqueeze(-1) * Bm  # (bsz, dim, L, N)
    h, last = _chunked_diag_scan(a, b, chunk)
    y = (h * Cm).sum(-1)  # (bsz, dim, L)
    if D is not None:
        y = y + u * D.float()[None, :, None]
    if z is not None:
        y = y * F.silu(z.float())
    y = y.to(in_dtype)
    return (y, last) if return_last_state else y


def selective_scan_step(
    state,
    u,
    delta,
    A,
    B,
    C,
    D=None,
    z=None,
    delta_bias=None,
    delta_softplus=False,
):
    """Mamba-1 selective scan for one time step.

    state: (batch, dim, N), float32       u, delta, z: (batch, dim)
    B, C: (batch, N) or (batch, G, N)     A: (dim, N)
    Returns (y, new_state) with y: (batch, dim).
    """
    in_dtype = u.dtype
    u = u.float()
    delta = delta.float()
    A = A.float()
    dim = u.shape[1]
    if delta_bias is not None:
        delta = delta + delta_bias.float()[None, :]
    if delta_softplus:
        delta = F.softplus(delta)
    Bm = _channel_state_step(B.float(), dim)
    Cm = _channel_state_step(C.float(), dim)

    new_state = torch.exp(delta.unsqueeze(-1) * A[None]) * state + (delta * u).unsqueeze(-1) * Bm
    y = (new_state * Cm).sum(-1)
    if D is not None:
        y = y + u * D.float()[None, :]
    if z is not None:
        y = y * F.silu(z.float())
    return y.to(in_dtype), new_state


# ---------------------------------------------------------------------------
# mamba2: scalar A per head
# ---------------------------------------------------------------------------


def _segsum(x):
    """Stable segment sums along the last axis.

    out[..., t, s] = x[..., s+1] + ... + x[..., t] for s <= t, and -inf for s > t.
    """
    T = x.shape[-1]
    cs = torch.cumsum(x, dim=-1)
    seg = cs.unsqueeze(-1) - cs.unsqueeze(-2)
    keep = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device))
    return seg.masked_fill(~keep, float("-inf"))


def _add_d_and_gate(y, x, D, z, d_layout):
    if D is not None:
        D = D.float()
        if D.dim() == 1:
            D = D.unsqueeze(-1)
        y = y + x * D.reshape(d_layout)
    if z is not None:
        y = y * F.silu(z.float())
    return y


def ssd_scan_parallel(
    x,
    dt,
    A,
    B,
    C,
    chunk_size=64,
    D=None,
    z=None,
    dt_bias=None,
    dt_softplus=False,
    return_final_states=False,
):
    """Mamba-2 (SSD) scan over a whole sequence, in the chunked form.

    x: (batch, L, H, P)    dt: (batch, L, H)    A: (H,)
    B, C: (batch, L, G, N) with H a multiple of G
    D: (H, P) or (H,)      z: (batch, L, H, P)  dt_bias: (H,)
    Returns y: (batch, L, H, P), and the final state (batch, H, P, N) when return_final_states is true.
    """
    in_dtype = x.dtype
    x = x.float()
    dt = dt.float()
    A = A.float()
    B = B.float()
    C = C.float()
    bsz, L, H, P = x.shape
    G, N = B.shape[2], B.shape[3]
    if H % G != 0:
        raise ValueError(f"H {H} is not a multiple of the number of groups {G}")
    if dt_bias is not None:
        dt = dt + dt_bias.float()[None, None, :]
    if dt_softplus:
        dt = F.softplus(dt)
    B = B.repeat_interleave(H // G, dim=2)  # (bsz, L, H, N)
    C = C.repeat_interleave(H // G, dim=2)

    Q = max(1, int(chunk_size))
    pad = (-L) % Q
    if pad:
        # Padded steps use dt = 0 and x = 0. They leave the state unchanged.
        x = F.pad(x, (0, 0, 0, 0, 0, pad))
        dt = F.pad(dt, (0, 0, 0, pad))
        B = F.pad(B, (0, 0, 0, 0, 0, pad))
        C = F.pad(C, (0, 0, 0, 0, 0, pad))
    nc = (L + pad) // Q

    X = (x * dt.unsqueeze(-1)).reshape(bsz, nc, Q, H, P)
    Bc = B.reshape(bsz, nc, Q, H, N)
    Cc = C.reshape(bsz, nc, Q, H, N)
    dA = (dt * A[None, None, :]).reshape(bsz, nc, Q, H).permute(0, 3, 1, 2)  # (bsz, H, nc, Q)
    dA_cs = torch.cumsum(dA, dim=-1)

    # 1. Output inside each chunk, from the inputs of the same chunk.
    Lmat = torch.exp(_segsum(dA))  # (bsz, H, nc, Q, Q)
    scores = torch.einsum("bclhn,bcshn->bhcls", Cc, Bc) * Lmat
    y_diag = torch.einsum("bhcls,bcshp->bclhp", scores, X)

    # 2. State at the end of each chunk, from the inputs of the same chunk.
    decay_to_end = torch.exp(dA_cs[..., -1:] - dA_cs)  # (bsz, H, nc, Q)
    Bw = Bc * decay_to_end.permute(0, 2, 3, 1).unsqueeze(-1)
    chunk_states = torch.einsum("bclhn,bclhp->bchpn", Bw, X)  # (bsz, nc, H, P, N)

    # 3. Pass the state from chunk to chunk.
    chunk_decay = torch.exp(dA_cs[..., -1])  # (bsz, H, nc)
    carry = torch.zeros_like(chunk_states[:, 0])
    starts = []
    for k in range(nc):
        starts.append(carry)
        carry = carry * chunk_decay[:, :, k, None, None] + chunk_states[:, k]
    starts = torch.stack(starts, dim=1)  # (bsz, nc, H, P, N)

    # 4. Output from the state at the start of each chunk.
    Cw = Cc * torch.exp(dA_cs).permute(0, 2, 3, 1).unsqueeze(-1)
    y_off = torch.einsum("bclhn,bchpn->bclhp", Cw, starts)

    y = (y_diag + y_off).reshape(bsz, nc * Q, H, P)[:, :L]
    x_orig = x[:, :L]
    y = _add_d_and_gate(y, x_orig, D, z, (1, 1, H, -1))
    y = y.to(in_dtype)
    return (y, carry) if return_final_states else y


def ssd_scan_step(
    state,
    x,
    dt,
    A,
    B,
    C,
    D=None,
    z=None,
    dt_bias=None,
    dt_softplus=False,
):
    """Mamba-2 (SSD) scan for one time step.

    state: (batch, H, P, N), float32     x, z: (batch, H, P)    dt: (batch, H)
    A: (H,)    B, C: (batch, G, N)       D: (H, P) or (H,)      dt_bias: (H,)
    Returns (y, new_state) with y: (batch, H, P).
    """
    in_dtype = x.dtype
    x = x.float()
    dt = dt.float()
    A = A.float()
    B = B.float()
    C = C.float()
    H = x.shape[1]
    G = B.shape[1]
    if H % G != 0:
        raise ValueError(f"H {H} is not a multiple of the number of groups {G}")
    if dt_bias is not None:
        dt = dt + dt_bias.float()[None, :]
    if dt_softplus:
        dt = F.softplus(dt)
    B = B.repeat_interleave(H // G, dim=1)  # (batch, H, N)
    C = C.repeat_interleave(H // G, dim=1)

    decay = torch.exp(dt * A[None, :])  # (batch, H)
    new_state = state * decay[:, :, None, None] + (dt.unsqueeze(-1) * x).unsqueeze(-1) * B.unsqueeze(2)
    y = (new_state * C.unsqueeze(2)).sum(-1)  # (batch, H, P)
    y = _add_d_and_gate(y, x, D, z, (1, H, -1))
    return y.to(in_dtype), new_state
