"""P3.1 and P3.2. Tests of models/vanilla.py (A0) and models/registry.py.

These tests run on CPU with the 'ref' mixer. The tests marked `fused` run only when mamba_ssm and CUDA are present.
They compare the fused mixer with RefMamba on the same weights. That check runs on the GPU laptop only.
"""
import math

import pytest
import torch
import torch.nn.functional as F

from models import registry
from models.vanilla import A0, GROUP_ORDER, N_ISSUE, RefMamba, RMSNorm, fused_available, resolve_backend

SIZES = {"operational": 5, "monitoring": 16, "mixed": 2}
FUSED = pytest.mark.skipif(not fused_available(), reason="needs mamba_ssm and CUDA (laptop only)")


def make_inputs(lengths, seed=0, t_max=None, sizes=SIZES):
    g = torch.Generator().manual_seed(seed)
    b = len(lengths)
    t = int(t_max or max(lengths))
    out = {}
    for name in GROUP_ORDER:
        c = sizes[name]
        out[f"x_{name}"] = torch.randn(b, t, c, generator=g)
        out[f"m_{name}"] = torch.rand(b, t, c, generator=g) < 0.05
    ln = torch.tensor(lengths, dtype=torch.int64)
    out["length"] = ln
    out["length_mask"] = torch.arange(t)[None, :] < ln[:, None]
    out["phase"] = torch.randint(0, 6, (b, t), generator=g)
    return out


def small_a0(seed=0, **kw):
    torch.manual_seed(seed)
    return A0(SIZES, backend="ref", **kw).eval()


# ---------------------------------------------------------------------------------------------- layout
def test_group_order_is_the_one_of_the_data_layer():
    ds = pytest.importorskip("data.datasets")
    assert tuple(ds.GROUP_ORDER) == tuple(GROUP_ORDER)


def test_refmamba_parameter_names_are_those_of_mamba_ssm():
    keys = set(RefMamba(64).state_dict())
    assert keys == {
        "in_proj.weight", "conv1d.weight", "conv1d.bias", "x_proj.weight", "dt_proj.weight", "dt_proj.bias", "A_log", "D",
        "out_proj.weight",
    }


def test_refmamba_shapes_follow_mamba_ssm():
    m = RefMamba(64, d_state=16, d_conv=4, expand=2)
    sd = m.state_dict()
    assert sd["in_proj.weight"].shape == (256, 64)
    assert sd["conv1d.weight"].shape == (128, 1, 4)
    assert sd["x_proj.weight"].shape == (4 + 32, 128)  # dt_rank = ceil(64 / 16) = 4
    assert sd["dt_proj.weight"].shape == (128, 4) and sd["dt_proj.bias"].shape == (128,)
    assert sd["A_log"].shape == (128, 16) and sd["D"].shape == (128,)
    assert sd["out_proj.weight"].shape == (64, 128)


def test_refmamba_initialization_follows_mamba_ssm():
    m = RefMamba(64)
    dt = F.softplus(m.dt_proj.bias)
    assert dt.min() >= 1e-3 - 1e-6 and dt.max() <= 0.1 + 1e-6  # dt_min and dt_max
    assert torch.allclose(torch.exp(m.A_log), torch.arange(1, 17, dtype=torch.float32).repeat(128, 1))  # A_n = -(n + 1)
    assert torch.equal(m.D, torch.ones(128))
    bound = m.dt_rank**-0.5
    assert m.dt_proj.weight.abs().max() <= bound + 1e-6


def test_rmsnorm_matches_the_formula():
    x = torch.randn(3, 5, 8)
    n = RMSNorm(8)
    with torch.no_grad():
        n.weight.copy_(torch.rand(8) + 0.5)
    want = x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * n.weight
    assert torch.allclose(n(x), want, atol=1e-6)


# ---------------------------------------------------------------------------------------------- registry
def test_registry_lists_a0():
    assert "A0" in registry.model_names()


def test_registry_unknown_name_stops():
    with pytest.raises(KeyError, match="unknown model"):
        registry.build_model("nope", SIZES, "ref")


def test_registry_duplicate_name_stops():
    with pytest.raises(ValueError, match="already registered"):
        registry.register("A0")(lambda sizes, backend: None)


def test_registry_builds_a0_with_the_plan_values():
    m = registry.build_model("A0", SIZES, "ref")
    assert isinstance(m, A0)
    assert m.config["d_model"] == 64 and m.config["n_blocks"] == 4
    assert m.config["d_state"] == 16 and m.config["d_conv"] == 4 and m.config["expand"] == 2
    assert m.config["n_issue"] == 19 and m.config["backend"] == "ref"
    assert len(m.blocks) == 4 and all(type(b.mixer).__name__ == "RefMamba" for b in m.blocks)


def test_registry_default_group_sizes_come_from_the_channel_file():
    assert registry.default_group_sizes() == SIZES  # configs/channels_ngafid.yaml: 5 operational, 16 monitoring, 2 mixed
    m = registry.build_model("A0", backend="ref")
    assert m.group_sizes == SIZES


def test_registry_refuses_values_that_differ_from_plan(monkeypatch):
    consts = registry.load_constants()
    consts["architecture"]["A0"]["d_model"] = 128
    monkeypatch.setattr(registry, "load_constants", lambda path=None: consts)
    with pytest.raises(ValueError, match="PLAN 4.3"):
        registry.build_model("A0", SIZES, "ref")


def test_resolve_backend():
    assert resolve_backend("ref") == "ref"
    assert resolve_backend("auto") in ("ref", "fused")
    if not fused_available():
        assert resolve_backend("auto") == "ref"
    with pytest.raises(ValueError):
        resolve_backend("triton")


# ---------------------------------------------------------------------------------------------- A0 behaviour
def test_a0_output_shapes_and_values_are_finite():
    m = small_a0()
    out = m(make_inputs([30, 20, 11]))
    assert out["binary_logit"].shape == (3,)
    assert out["issue_logits"].shape == (3, N_ISSUE)
    assert out["R"].shape == (3, 64) and out["R"].dtype == torch.float32
    assert all(torch.isfinite(v).all() for v in out.values())


def test_a0_parameter_count_matches_the_arithmetic(constants):
    arch = constants
    d, n, dc, ex = 64, arch["D_STATE"], arch["D_CONV"], arch["EXPAND"]
    di, r = ex * d, math.ceil(d / 16)
    block = d + d * 2 * di + (di * dc + di) + di * (r + 2 * n) + (r * di + di) + di * n + di + di * d
    n_in = 2 * sum(SIZES.values())
    want = 4 * block + (n_in * d + d) + d + (d + 1) + (d * 19 + 19)
    assert small_a0().n_params == want


def test_a0_is_causal():
    m = small_a0()
    a = make_inputs([40])
    b = {k: v.clone() for k, v in a.items()}
    b["x_monitoring"][:, 25:] += 5.0  # change the input from step 25 on
    b["m_mixed"][:, 25:] = ~b["m_mixed"][:, 25:]
    with torch.no_grad():
        ha, _ = m.encode(a)
        hb, _ = m.encode(b)
    assert torch.equal(ha[:, :25], hb[:, :25])
    assert not torch.allclose(ha[:, 25:], hb[:, 25:])


def test_a0_padding_does_not_change_a_flight(rel_err, constants):
    m = small_a0()
    lengths = [37, 21, 50]
    batch = make_inputs(lengths, seed=1)
    with torch.no_grad():
        out_b = m(batch)
        for i, ln in enumerate(lengths):
            single = {k: (v[i : i + 1, :ln] if v.dim() > 1 else v[i : i + 1]) for k, v in batch.items()}
            single["length"] = torch.tensor([ln])
            out_s = m(single)
            for key in ("R", "binary_logit", "issue_logits"):
                assert rel_err(out_b[key][i : i + 1], out_s[key]) < constants["TOL_REL_EQUIV"], (i, key)


def test_a0_garbage_in_padded_steps_does_not_change_the_output():
    m = small_a0()
    a = make_inputs([30, 12], seed=2)
    b = {k: v.clone() for k, v in a.items()}
    pad = ~b["length_mask"]
    for g in GROUP_ORDER:
        b[f"x_{g}"][pad] = 1e3
        b[f"m_{g}"][pad] = True
    with torch.no_grad():
        oa, ob = m(a), m(b)
    for key in oa:
        assert torch.equal(oa[key], ob[key]), key


def test_a0_uses_every_group_and_every_mask():
    m = small_a0()
    batch = make_inputs([25, 25], seed=3)
    for g in GROUP_ORDER:
        batch[f"x_{g}"].requires_grad_(True)
    out = m(batch)
    (out["binary_logit"].sum() + out["issue_logits"].sum()).backward()
    for g in GROUP_ORDER:
        assert batch[f"x_{g}"].grad.abs().sum() > 0, f"no gradient reaches x_{g}"
    for g in GROUP_ORDER:  # a mask is an input too: flipping it changes the output
        flipped = {k: v.clone() for k, v in batch.items()}
        flipped[f"x_{g}"] = batch[f"x_{g}"].detach()
        flipped[f"m_{g}"] = ~flipped[f"m_{g}"]
        with torch.no_grad():
            assert not torch.allclose(m(flipped)["R"], out["R"].detach()), f"m_{g} has no effect"


def test_a0_does_not_use_the_phase():
    m = small_a0()
    a = make_inputs([30, 18], seed=4)
    b = {k: v.clone() for k, v in a.items()}
    b["phase"] = (b["phase"] + 3) % 6
    with torch.no_grad():
        oa, ob = m(a), m(b)
    for key in oa:
        assert torch.equal(oa[key], ob[key]), key


def test_pool_is_the_mean_over_valid_steps():
    h = torch.randn(2, 6, 4)
    mask = torch.tensor([[1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=torch.bool)
    r = A0.pool(h, mask)
    assert torch.allclose(r[0], h[0, :3].mean(0), atol=1e-6)
    assert torch.allclose(r[1], h[1].mean(0), atol=1e-6)
    assert torch.equal(A0.pool(h, torch.zeros(2, 6, dtype=torch.bool)), torch.zeros(2, 4))


def test_a0_runs_under_bf16_autocast():
    m = small_a0()
    batch = make_inputs([30, 20], seed=5)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        out = m(batch)
    assert all(torch.isfinite(v.float()).all() for v in out.values())


def test_a0_loss_goes_down_on_a_small_batch():
    torch.manual_seed(0)
    m = A0(SIZES, backend="ref")
    batch = make_inputs([24] * 6, seed=6)
    y = torch.tensor([0, 1, 0, 1, 1, 0], dtype=torch.float32)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.01)
    losses = []
    for _ in range(40):
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(m(batch)["binary_logit"], y)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.5 * losses[0]


def test_same_seed_gives_the_same_model():
    a, b = small_a0(seed=7), small_a0(seed=7)
    for (ka, va), (kb, vb) in zip(a.state_dict().items(), b.state_dict().items()):
        assert ka == kb and torch.equal(va, vb)


# ---------------------------------------------------------------------------------------------- fused versus ref (laptop only)
@FUSED
def test_fused_mixer_equals_refmamba_on_the_same_weights(rel_err, constants):
    from mamba_ssm import Mamba

    torch.manual_seed(0)
    fused = Mamba(d_model=64, d_state=16, d_conv=4, expand=2).cuda().eval()
    ref = RefMamba(64, d_state=16, d_conv=4, expand=2).cuda().eval()
    assert set(fused.state_dict()) == set(ref.state_dict())  # same parameter names
    ref.load_state_dict(fused.state_dict())
    x = torch.randn(2, 300, 64, device="cuda")
    with torch.no_grad():
        err = rel_err(fused(x), ref(x))
    assert err < constants["TOL_REL_EQUIV"], err


@FUSED
def test_a0_fused_equals_a0_ref_on_the_same_weights(rel_err, constants):
    torch.manual_seed(0)
    fused = A0(SIZES, backend="fused").cuda().eval()
    ref = A0(SIZES, backend="ref").cuda().eval()
    ref.load_state_dict(fused.state_dict())
    batch = {k: v.cuda() for k, v in make_inputs([300, 210], seed=8).items()}
    with torch.no_grad():
        of, orf = fused(batch), ref(batch)
    for key in ("R", "binary_logit", "issue_logits"):
        assert rel_err(of[key], orf[key]) < constants["TOL_REL_EQUIV"], key


@FUSED
def test_a0_fused_trains_under_bf16_autocast():
    torch.manual_seed(0)
    m = A0(SIZES, backend="fused").cuda()
    batch = {k: v.cuda() for k, v in make_inputs([400, 300], seed=9).items()}
    y = torch.tensor([0.0, 1.0], device="cuda")
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    for _ in range(3):
        opt.zero_grad()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = F.binary_cross_entropy_with_logits(m(batch)["binary_logit"].float(), y)
        loss.backward()
        opt.step()
    assert torch.isfinite(loss)
