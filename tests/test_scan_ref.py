"""Unit tests for models/scan_ref.py.

The references here are explicit float64 loops. They share no code with scan_ref.
The gates G0.2 and G0.3 are in tests/test_p0_gates.py.
"""

import pytest
import torch

from models.scan_ref import (
    selective_scan_parallel,
    selective_scan_step,
    ssd_scan_parallel,
    ssd_scan_step,
)

TIGHT = 1e-5  # fp32 scan_ref against an fp64 loop


# ---------------------------------------------------------------------------
# independent references
# ---------------------------------------------------------------------------


def naive_mamba1(u, delta, A, B, C, D=None, z=None, delta_bias=None, delta_softplus=False):
    u, delta, A, B, C = (t.double() for t in (u, delta, A, B, C))
    bsz, dim, L = u.shape
    n = A.shape[1]
    if delta_bias is not None:
        delta = delta + delta_bias.double().view(1, -1, 1)
    if delta_softplus:
        delta = torch.log1p(torch.exp(delta))
    groups = None if B.dim() == 3 else B.shape[1]
    y = torch.zeros(bsz, dim, L, dtype=torch.float64)
    h = torch.zeros(bsz, dim, n, dtype=torch.float64)
    for t in range(L):
        for d in range(dim):
            if groups is None:
                Bt, Ct = B[:, :, t], C[:, :, t]
            else:
                g = d // (dim // groups)
                Bt, Ct = B[:, g, :, t], C[:, g, :, t]
            decay = torch.exp(delta[:, d, t].unsqueeze(-1) * A[d])
            h[:, d] = decay * h[:, d] + (delta[:, d, t] * u[:, d, t]).unsqueeze(-1) * Bt
            y[:, d, t] = (h[:, d] * Ct).sum(-1)
    if D is not None:
        y = y + u * D.double().view(1, -1, 1)
    if z is not None:
        y = y * torch.nn.functional.silu(z.double())
    return y, h


def naive_mamba2(x, dt, A, B, C, D=None, z=None, dt_bias=None, dt_softplus=False):
    x, dt, A, B, C = (t.double() for t in (x, dt, A, B, C))
    bsz, L, H, P = x.shape
    G, N = B.shape[2], B.shape[3]
    if dt_bias is not None:
        dt = dt + dt_bias.double().view(1, 1, -1)
    if dt_softplus:
        dt = torch.log1p(torch.exp(dt))
    state = torch.zeros(bsz, H, P, N, dtype=torch.float64)
    y = torch.zeros(bsz, L, H, P, dtype=torch.float64)
    for t in range(L):
        for h in range(H):
            g = h // (H // G)
            decay = torch.exp(dt[:, t, h] * A[h]).view(bsz, 1, 1)
            inp = (dt[:, t, h].view(bsz, 1, 1) * x[:, t, h].unsqueeze(-1)) * B[:, t, g].unsqueeze(1)
            state[:, h] = decay * state[:, h] + inp
            y[:, t, h] = (state[:, h] * C[:, t, g].unsqueeze(1)).sum(-1)
    if D is not None:
        Dd = D.double()
        y = y + x * (Dd.view(1, 1, H, 1) if Dd.dim() == 1 else Dd.view(1, 1, H, P))
    if z is not None:
        y = y * torch.nn.functional.silu(z.double())
    return y, state


# ---------------------------------------------------------------------------
# input builders
# ---------------------------------------------------------------------------


def m1_inputs(case, seed=0):
    b, d, n, L, g, _chunk = case
    gen = torch.Generator().manual_seed(seed)

    def r(*shape):
        return torch.randn(*shape, generator=gen)

    u = r(b, d, L)
    delta = r(b, d, L) * 0.5
    A = -torch.exp(r(d, n))
    bc = (b, n, L) if g is None else (b, g, n, L)
    return dict(u=u, delta=delta, A=A, B=r(*bc), C=r(*bc), D=r(d), z=r(b, d, L), bias=r(d))


def m1_kwargs(inp, opts):
    if opts == "plain":
        return {}
    return dict(D=inp["D"], z=inp["z"], delta_bias=inp["bias"], delta_softplus=True)


def m2_inputs(case, seed=0):
    b, L, H, P, N, G, _Q = case
    gen = torch.Generator().manual_seed(seed)

    def r(*shape):
        return torch.randn(*shape, generator=gen)

    return dict(
        x=r(b, L, H, P), dt=r(b, L, H) * 0.5, A=-torch.exp(r(H)), B=r(b, L, G, N), C=r(b, L, G, N),
        D_full=r(H, P), D_head=r(H), z=r(b, L, H, P), bias=r(H),
    )


# ---------------------------------------------------------------------------
# mamba1
# ---------------------------------------------------------------------------

M1_CASES = [  # (batch, dim, N, L, groups, chunk)
    (2, 6, 4, 1, None, None),
    (2, 6, 4, 37, None, None),
    (2, 6, 4, 37, None, 5),
    (2, 6, 8, 64, 2, 64),
    (1, 6, 4, 50, 3, 1),
    (2, 6, 4, 130, 6, 11),
]


@pytest.mark.parametrize("opts", ["plain", "all"])
@pytest.mark.parametrize("case", M1_CASES, ids=str)
def test_mamba1_parallel_matches_naive(case, opts, rel_err):
    inp = m1_inputs(case)
    kw = m1_kwargs(inp, opts)
    y_ref, h_ref = naive_mamba1(inp["u"], inp["delta"], inp["A"], inp["B"], inp["C"], **kw)
    y, last = selective_scan_parallel(
        inp["u"], inp["delta"], inp["A"], inp["B"], inp["C"], return_last_state=True, chunk=case[5], **kw
    )
    assert y.shape == inp["u"].shape and last.shape == h_ref.shape
    assert rel_err(y, y_ref) < TIGHT
    assert rel_err(last, h_ref) < TIGHT


@pytest.mark.parametrize("case", M1_CASES[1:4], ids=str)
def test_mamba1_step_matches_naive(case, rel_err):
    inp = m1_inputs(case)
    kw = m1_kwargs(inp, "all")
    y_ref, h_ref = naive_mamba1(inp["u"], inp["delta"], inp["A"], inp["B"], inp["C"], **kw)
    b, d, n, L, _g, _chunk = case
    state = torch.zeros(b, d, n)
    ys = []
    for t in range(L):
        yt, state = selective_scan_step(
            state, inp["u"][..., t], inp["delta"][..., t], inp["A"], inp["B"][..., t], inp["C"][..., t],
            D=kw["D"], z=kw["z"][..., t], delta_bias=kw["delta_bias"], delta_softplus=True,
        )
        ys.append(yt)
    assert rel_err(torch.stack(ys, dim=-1), y_ref) < TIGHT
    assert rel_err(state, h_ref) < TIGHT


def test_mamba1_step_does_not_change_its_input_state():
    inp = m1_inputs(M1_CASES[1])
    state = torch.randn(2, 6, 4)
    before = state.clone()
    selective_scan_step(state, inp["u"][..., 0], inp["delta"][..., 0].abs(), inp["A"], inp["B"][..., 0], inp["C"][..., 0])
    assert torch.equal(state, before)


def test_mamba1_large_decay_is_finite_and_exact(rel_err):
    # delta * |A| up to about 400 per step. exp() underflows to 0. The result must stay finite and exact.
    b, d, n, L = 2, 4, 4, 100
    gen = torch.Generator().manual_seed(1)
    u = torch.randn(b, d, L, generator=gen)
    delta = 40.0 * torch.rand(b, d, L, generator=gen)
    A = -(10.0 * torch.rand(d, n, generator=gen) + 1.0)
    B = torch.randn(b, n, L, generator=gen)
    C = torch.randn(b, n, L, generator=gen)
    y = selective_scan_parallel(u, delta, A, B, C)
    y_ref, _ = naive_mamba1(u, delta, A, B, C)
    assert torch.isfinite(y).all()
    assert rel_err(y, y_ref) < TIGHT


def test_mamba1_long_sequence_state_stays_correct(rel_err):
    # Long sequence with slow decay: the carry between chunks must not drift.
    b, d, n, L = 1, 2, 4, 1500
    gen = torch.Generator().manual_seed(2)
    u = torch.randn(b, d, L, generator=gen)
    delta = 0.002 * torch.rand(b, d, L, generator=gen) + 0.001
    A = -torch.rand(d, n, generator=gen) - 0.5
    B = torch.randn(b, n, L, generator=gen)
    C = torch.randn(b, n, L, generator=gen)
    y, last = selective_scan_parallel(u, delta, A, B, C, return_last_state=True)
    y_ref, h_ref = naive_mamba1(u, delta, A, B, C)
    assert rel_err(y, y_ref) < TIGHT and rel_err(last, h_ref) < TIGHT


def test_mamba1_dtype_follows_input():
    inp = m1_inputs(M1_CASES[1])
    y, last = selective_scan_parallel(
        inp["u"].bfloat16(), inp["delta"].bfloat16(), inp["A"], inp["B"], inp["C"], return_last_state=True
    )
    assert y.dtype == torch.bfloat16 and last.dtype == torch.float32


def test_mamba1_gradients_parallel_equal_step_loop(rel_err):
    case = (2, 4, 4, 23, 2, 5)
    inp = m1_inputs(case)
    names = ["u", "delta", "A", "B", "C"]

    def leaves():
        return {k: inp[k].clone().requires_grad_(True) for k in names}

    w = torch.randn(2, 4, 23, generator=torch.Generator().manual_seed(3))
    p = leaves()
    y = selective_scan_parallel(p["u"], p["delta"].abs(), p["A"], p["B"], p["C"], chunk=case[5])
    g_par = torch.autograd.grad((y * w).sum(), [p[k] for k in names])

    s = leaves()
    state = torch.zeros(2, 4, 4)
    ys = []
    for t in range(23):
        yt, state = selective_scan_step(state, s["u"][..., t], s["delta"][..., t].abs(), s["A"], s["B"][..., t], s["C"][..., t])
        ys.append(yt)
    g_step = torch.autograd.grad((torch.stack(ys, dim=-1) * w).sum(), [s[k] for k in names])
    for name, a, b in zip(names, g_par, g_step):
        assert torch.isfinite(a).all(), name
        assert rel_err(a, b) < 1e-4, name


# ---------------------------------------------------------------------------
# mamba2
# ---------------------------------------------------------------------------

M2_CASES = [  # (batch, L, H, P, N, G, chunk)
    (2, 1, 4, 4, 8, 1, 8),
    (2, 37, 4, 4, 8, 2, 16),
    (2, 64, 4, 8, 8, 4, 64),
    (1, 70, 6, 4, 4, 3, 32),
]


def m2_kwargs(inp, opts):
    if opts == "plain":
        return {}
    D = inp["D_full"] if opts == "all_D_full" else inp["D_head"]
    return dict(D=D, z=inp["z"], dt_bias=inp["bias"], dt_softplus=True)


@pytest.mark.parametrize("opts", ["plain", "all_D_full", "all_D_head"])
@pytest.mark.parametrize("case", M2_CASES, ids=str)
def test_mamba2_parallel_matches_naive(case, opts, rel_err):
    inp = m2_inputs(case)
    kw = m2_kwargs(inp, opts)
    y_ref, s_ref = naive_mamba2(inp["x"], inp["dt"].abs() if opts == "plain" else inp["dt"], inp["A"], inp["B"], inp["C"], **kw)
    dt = inp["dt"].abs() if opts == "plain" else inp["dt"]
    y, final = ssd_scan_parallel(
        inp["x"], dt, inp["A"], inp["B"], inp["C"], chunk_size=case[6], return_final_states=True, **kw
    )
    assert y.shape == inp["x"].shape and final.shape == s_ref.shape
    assert rel_err(y, y_ref) < TIGHT
    assert rel_err(final, s_ref) < TIGHT


@pytest.mark.parametrize("case", M2_CASES[1:3], ids=str)
def test_mamba2_step_matches_naive(case, rel_err):
    inp = m2_inputs(case)
    kw = m2_kwargs(inp, "all_D_full")
    y_ref, s_ref = naive_mamba2(inp["x"], inp["dt"], inp["A"], inp["B"], inp["C"], **kw)
    b, L, H, P, N, _G, _Q = case
    state = torch.zeros(b, H, P, N)
    ys = []
    for t in range(L):
        yt, state = ssd_scan_step(
            state, inp["x"][:, t], inp["dt"][:, t], inp["A"], inp["B"][:, t], inp["C"][:, t],
            D=kw["D"], z=kw["z"][:, t], dt_bias=kw["dt_bias"], dt_softplus=True,
        )
        ys.append(yt)
    assert rel_err(torch.stack(ys, dim=1), y_ref) < TIGHT
    assert rel_err(state, s_ref) < TIGHT


def test_mamba2_chunk_size_does_not_change_the_result(rel_err):
    case = (2, 70, 4, 4, 8, 2, 0)
    inp = m2_inputs(case)
    outs = [ssd_scan_parallel(inp["x"], inp["dt"].abs(), inp["A"], inp["B"], inp["C"], chunk_size=q) for q in (1, 7, 16, 70, 128)]
    for other in outs[1:]:
        assert rel_err(other, outs[0]) < TIGHT


def test_mamba2_large_decay_is_finite_and_exact(rel_err):
    case = (2, 96, 4, 4, 8, 1, 32)
    inp = m2_inputs(case)
    dt = 30.0 * torch.rand(2, 96, 4, generator=torch.Generator().manual_seed(4))
    A = -(5.0 * torch.rand(4, generator=torch.Generator().manual_seed(5)) + 1.0)
    y = ssd_scan_parallel(inp["x"], dt, A, inp["B"], inp["C"], chunk_size=32)
    y_ref, _ = naive_mamba2(inp["x"], dt, A, inp["B"], inp["C"])
    assert torch.isfinite(y).all()
    assert rel_err(y, y_ref) < TIGHT


def test_mamba2_gradients_parallel_equal_step_loop(rel_err):
    case = (2, 21, 4, 4, 4, 2, 8)
    inp = m2_inputs(case)
    names = ["x", "dt", "A", "B", "C"]
    w = torch.randn(2, 21, 4, 4, generator=torch.Generator().manual_seed(6))

    def leaves():
        return {k: inp[k].clone().requires_grad_(True) for k in names}

    p = leaves()
    y = ssd_scan_parallel(p["x"], p["dt"].abs(), p["A"], p["B"], p["C"], chunk_size=case[6])
    g_par = torch.autograd.grad((y * w).sum(), [p[k] for k in names])

    s = leaves()
    state = torch.zeros(2, 4, 4, 4)
    ys = []
    for t in range(21):
        yt, state = ssd_scan_step(state, s["x"][:, t], s["dt"][:, t].abs(), s["A"], s["B"][:, t], s["C"][:, t])
        ys.append(yt)
    g_step = torch.autograd.grad((torch.stack(ys, dim=1) * w).sum(), [s[k] for k in names])
    for name, a, b in zip(names, g_par, g_step):
        assert torch.isfinite(a).all(), name
        assert rel_err(a, b) < 1e-4, name


def test_group_count_must_divide_dimension():
    inp = m1_inputs((2, 6, 4, 10, 4, None))
    with pytest.raises(ValueError):
        selective_scan_parallel(inp["u"], inp["delta"].abs(), inp["A"], inp["B"], inp["C"])
