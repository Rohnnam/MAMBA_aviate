"""P0 GATE checks G0.1 to G0.4. (G0.5 is "pytest runs with no failures".)

G0.1 and G0.2 need a CUDA device and mamba_ssm. They skip when either is missing.
Before lock-P0, run this file on the GPU machine and read the skip reasons. A skipped
gate has not passed.
"""

import pytest
import torch

from models.scan_ref import (
    selective_scan_parallel,
    selective_scan_step,
    ssd_scan_parallel,
    ssd_scan_step,
)
from utils.seed import set_seed

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")


def _random_m1(b, d, n, L, groups, device="cpu"):
    gen = torch.Generator().manual_seed(0)

    def r(*shape):
        return torch.randn(*shape, generator=gen).to(device)

    bc = (b, n, L) if groups is None else (b, groups, n, L)
    return dict(
        u=r(b, d, L),
        delta=(torch.rand(b, d, L, generator=gen) * 0.2 + 0.01).to(device),
        A=-torch.exp(r(d, n)),
        B=r(*bc),
        C=r(*bc),
        D=r(d),
        z=r(b, d, L),
        delta_bias=r(d),
    )


# ---------------------------------------------------------------------------
# G0.3: scan_ref step path equals its parallel path
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("groups", [None, 2])
def test_G0_3_mamba1_step_equals_parallel(constants, rel_err, groups):
    tol = constants["TOL_REL_EQUIV"]
    b, d, n, L = 2, 8, constants["D_STATE"], 300
    t = _random_m1(b, d, n, L, groups)
    kw = dict(D=t["D"], z=t["z"], delta_bias=t["delta_bias"], delta_softplus=True)
    y_par, last_par = selective_scan_parallel(t["u"], t["delta"], t["A"], t["B"], t["C"], return_last_state=True, **kw)
    state = torch.zeros(b, d, n)
    ys = []
    for i in range(L):
        yi, state = selective_scan_step(
            state, t["u"][..., i], t["delta"][..., i], t["A"], t["B"][..., i], t["C"][..., i],
            D=t["D"], z=t["z"][..., i], delta_bias=t["delta_bias"], delta_softplus=True,
        )
        ys.append(yi)
    assert rel_err(torch.stack(ys, dim=-1), y_par) <= tol
    assert rel_err(state, last_par) <= tol


@pytest.mark.parametrize("groups", [1, 2])
def test_G0_3_mamba2_step_equals_parallel(constants, rel_err, groups):
    tol = constants["TOL_REL_EQUIV"]
    gen = torch.Generator().manual_seed(0)

    def r(*shape):
        return torch.randn(*shape, generator=gen)

    b, L, H, P, N = 2, 200, 4, 8, constants["D_STATE"]
    x, dt, A = r(b, L, H, P), r(b, L, H) * 0.5, -torch.exp(r(H))
    B, C = r(b, L, groups, N), r(b, L, groups, N)
    D, z, dt_bias = r(H, P), r(b, L, H, P), r(H)
    kw = dict(D=D, dt_bias=dt_bias, dt_softplus=True)
    y_par, final_par = ssd_scan_parallel(x, dt, A, B, C, chunk_size=64, z=z, return_final_states=True, **kw)
    state = torch.zeros(b, H, P, N)
    ys = []
    for i in range(L):
        yi, state = ssd_scan_step(state, x[:, i], dt[:, i], A, B[:, i], C[:, i], z=z[:, i], **kw)
        ys.append(yi)
    assert rel_err(torch.stack(ys, dim=1), y_par) <= tol
    assert rel_err(state, final_par) <= tol


# ---------------------------------------------------------------------------
# G0.4: two forward passes with seed 0 give identical outputs
# ---------------------------------------------------------------------------


class _TinyScanNet(torch.nn.Module):
    """Linear maps feeding scan_ref. Used for the CPU check of G0.4."""

    def __init__(self, d_model=32, d_state=16):
        super().__init__()
        self.inp = torch.nn.Linear(d_model, d_model)
        self.dt = torch.nn.Linear(d_model, d_model)
        self.B = torch.nn.Linear(d_model, d_state)
        self.C = torch.nn.Linear(d_model, d_state)
        self.A_log = torch.nn.Parameter(torch.log(torch.arange(1, d_state + 1).float()).repeat(d_model, 1))
        self.D = torch.nn.Parameter(torch.ones(d_model))

    def forward(self, x):
        u = self.inp(x).transpose(1, 2)
        delta = self.dt(x).transpose(1, 2)
        y = selective_scan_parallel(
            u, delta, -torch.exp(self.A_log), self.B(x).transpose(1, 2), self.C(x).transpose(1, 2),
            D=self.D, delta_softplus=True,
        )
        return y.transpose(1, 2)


def _forward_with_seed(seed):
    set_seed(seed)
    model = _TinyScanNet()
    x = torch.randn(2, 64, 32)
    with torch.no_grad():
        return model(x)


def test_G0_4_two_forward_passes_with_seed_0_are_identical():
    assert torch.equal(_forward_with_seed(0), _forward_with_seed(0))


def test_G0_4_a_different_seed_gives_a_different_output():
    assert not torch.equal(_forward_with_seed(0), _forward_with_seed(1))


# ---------------------------------------------------------------------------
# G0.1, G0.2, G0.4 on the GPU with mamba_ssm
# ---------------------------------------------------------------------------


def _mamba_block(constants):
    from mamba_ssm import Mamba

    return Mamba(
        d_model=64, d_state=constants["D_STATE"], d_conv=constants["D_CONV"], expand=constants["EXPAND"]
    ).cuda()


@gpu
def test_G0_1_mamba_ssm_block_forward_runs_on_gpu(constants):
    pytest.importorskip("mamba_ssm")
    set_seed(0)
    model = _mamba_block(constants)
    x = torch.randn(2, 128, 64, device="cuda")
    y = model(x)
    torch.cuda.synchronize()
    assert y.shape == x.shape and torch.isfinite(y).all()


@gpu
@pytest.mark.parametrize("extras", [False, True])
@pytest.mark.parametrize("groups", [None, 1, 2])
def test_G0_2_scan_ref_parallel_equals_mamba_ssm_selective_scan(constants, rel_err, groups, extras):
    pytest.importorskip("mamba_ssm")
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn

    tol = constants["TOL_REL_EQUIV"]
    b, d, n, L = 2, 64, constants["D_STATE"], 500
    t = _random_m1(b, d, n, L, groups, device="cuda")
    kw = {}
    if extras:
        kw = dict(D=t["D"], z=t["z"], delta_bias=t["delta_bias"], delta_softplus=True)
    y_ref, last_ref = selective_scan_fn(t["u"], t["delta"], t["A"], t["B"], t["C"], return_last_state=True, **kw)
    y, last = selective_scan_parallel(t["u"], t["delta"], t["A"], t["B"], t["C"], return_last_state=True, **kw)
    assert rel_err(y, y_ref) <= tol
    assert rel_err(last, last_ref) <= tol


@gpu
def test_G0_4_two_forward_passes_with_seed_0_are_identical_mamba_ssm_gpu(constants):
    pytest.importorskip("mamba_ssm")
    outs = []
    for _ in range(2):
        set_seed(0)
        model = _mamba_block(constants)
        x = torch.randn(2, 128, 64, device="cuda")
        with torch.no_grad():
            outs.append(model(x))
    assert torch.equal(outs[0], outs[1])


@gpu
def test_extra_ssd_scan_matches_mamba_ssm_triton_kernel(rel_err):
    """Not a gate. A check of the mamba2 argument conventions against the Triton kernel.

    The tolerance is 1e-2, not TOL_REL_EQUIV. Triton may use TF32 inside its matrix products.
    """
    pytest.importorskip("mamba_ssm")
    from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined

    set_seed(0)
    b, L, H, P, N, G = 2, 300, 4, 32, 16, 1
    x = torch.randn(b, L, H, P, device="cuda")
    dt = torch.randn(b, L, H, device="cuda") * 0.5
    A = -torch.exp(torch.randn(H, device="cuda"))
    B = torch.randn(b, L, G, N, device="cuda")
    C = torch.randn(b, L, G, N, device="cuda")
    D = torch.randn(H, device="cuda")
    z = torch.randn(b, L, H, P, device="cuda")
    dt_bias = torch.randn(H, device="cuda") * 0.5
    kw = dict(D=D, z=z, dt_bias=dt_bias, dt_softplus=True)
    y_ref = mamba_chunk_scan_combined(x, dt, A, B, C, chunk_size=64, **kw)
    y = ssd_scan_parallel(x, dt, A, B, C, chunk_size=64, **kw)
    assert rel_err(y, y_ref) <= 1e-2
