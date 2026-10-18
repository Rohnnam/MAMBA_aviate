"""P4A. Tests of models/ssm_block.py and models/fleetstate.py (two-stack model, registered as A1). CPU, 'ref' mixer.
The tests marked `fused` run on the GPU laptop only. They compare the fused mixer with the reference step path."""
import math

import numpy as np
import pytest
import torch

from models import fleetstate as fs
from models import registry
from models.ssm_block import SSMBlock, mamba1_init_state, mamba1_step
from models.vanilla import A0, GROUP_ORDER, RefMamba, fused_available
from tests.p3_synth import GROUP_SIZES, SynthDS, make_groups
from tests.test_p3_models import SIZES, make_inputs

FUSED = pytest.mark.skipif(not fused_available(), reason="needs mamba_ssm and CUDA (laptop only)")


def small(seed=0, d_model=32, **kw):
    torch.manual_seed(seed)
    return fs.FleetState(SIZES, d_model=d_model, backend="ref", **kw).eval()


def randomize(model, seed=1, scale=0.3):
    """Move every parameter away from its initial value, so that a test does not pass because of a trivial init."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(scale * torch.randn(p.shape, generator=g) * (p.abs().mean() + 0.05))
    return model


# ---------------------------------------------------------------------------------------------- block step
def test_block_step_equals_parallel_block(rel_err):
    torch.manual_seed(0)
    blk = SSMBlock(32, 16, 4, 2, "ref").eval()
    x = torch.randn(3, 20, 32)
    with torch.no_grad():
        full = blk(x)
        st = blk.init_state(3)
        ys = []
        for t in range(20):
            y, st = blk.step(x[:, t], st)
            ys.append(y)
    assert rel_err(torch.stack(ys, 1), full) <= 1e-3


def test_mixer_step_does_not_change_its_input_state():
    torch.manual_seed(0)
    m = RefMamba(32).eval()
    st = mamba1_init_state(m, 2)
    st["conv"].add_(1.0)
    st["ssm"].add_(1.0)
    before = {k: v.clone() for k, v in st.items()}
    mamba1_step(m, torch.randn(2, 32), st)
    assert all(torch.equal(st[k], before[k]) for k in st)


def test_new_state_is_zero_and_has_the_documented_shapes():
    m = RefMamba(32, d_state=16, d_conv=4, expand=2)
    st = mamba1_init_state(m, 5)
    assert st["conv"].shape == (5, 64, 3) and st["ssm"].shape == (5, 64, 16)
    assert float(st["conv"].abs().sum() + st["ssm"].abs().sum()) == 0.0 and st["ssm"].dtype == torch.float32


# ---------------------------------------------------------------------------------------------- model
def test_forward_shapes_and_keys():
    m = small()
    out = m(make_inputs([12, 7, 20]))
    assert set(out) == {"binary_logit", "issue_logits", "R"}
    assert out["binary_logit"].shape == (3,) and out["issue_logits"].shape == (3, 19) and out["R"].shape == (3, 32)
    assert all(torch.isfinite(v).all() for v in out.values())


def test_R_is_the_mean_of_the_health_stack_output_over_valid_steps():
    m = small()
    inp = make_inputs([12, 7, 20])
    with torch.no_grad():
        h, mask = m.encode(inp)
        want = torch.stack([h[i, :n].mean(0) for i, n in enumerate([12, 7, 20])])
        assert torch.allclose(m(inp)["R"], want, atol=1e-5)


def test_right_padding_does_not_change_the_output():
    m = small()
    a = make_inputs([10, 6], t_max=10)
    b = make_inputs([10, 6], t_max=25)
    # same first 10 steps of flight 0, and the same flight 1 values on its 6 valid steps
    for g in GROUP_ORDER:
        for p in ("x", "m"):
            b[f"{p}_{g}"][:, :10] = a[f"{p}_{g}"]
    with torch.no_grad():
        assert torch.allclose(m(a)["R"], m(b)["R"], atol=1e-5)


def test_the_model_is_causal():
    m = small()
    inp = make_inputs([16])
    alt = {k: v.clone() for k, v in inp.items()}
    alt["x_operational"][:, 10:] += 5.0
    alt["x_monitoring"][:, 10:] -= 5.0
    with torch.no_grad():
        h1, _ = m.encode(inp)
        h2, _ = m.encode(alt)
    assert torch.allclose(h1[:, :10], h2[:, :10], atol=1e-5) and not torch.allclose(h1[:, 10:], h2[:, 10:])


def test_context_stack_output_reaches_the_health_stack():
    """The operational channels have an effect, but only through the health stack."""
    m = randomize(small())
    inp = make_inputs([14, 9])
    alt = dict(inp)
    alt["x_operational"] = inp["x_operational"] + 1.0
    with torch.no_grad():
        assert not torch.allclose(m(inp)["binary_logit"], m(alt)["binary_logit"])


# ---------------------------------------------------------------------------------------------- G4A.1
def test_g4a1_heads_get_only_health_stack_tensors():
    m = randomize(small())
    inp = make_inputs([14, 9, 11])
    seen = {}
    hooks = [
        m.health_norm.register_forward_hook(lambda mod, i, o: seen.__setitem__("health_out", o.detach())),
        m.ctx_norm.register_forward_hook(lambda mod, i, o: seen.__setitem__("ctx_out", o.detach())),
        m.binary_head.register_forward_pre_hook(lambda mod, a: seen.__setitem__("binary_in", a[0].detach())),
        m.issue_head.register_forward_pre_hook(lambda mod, a: seen.__setitem__("issue_in", a[0].detach())),
    ]
    with torch.no_grad():
        m(inp)
    for hk in hooks:
        hk.remove()
    want = A0.pool(seen["health_out"], inp["length_mask"])
    assert torch.equal(seen["binary_in"], want) and torch.equal(seen["issue_in"], want)
    ctx_pooled = A0.pool(seen["ctx_out"], inp["length_mask"])
    assert not torch.allclose(seen["binary_in"], ctx_pooled)
    # the heads have exactly d_model inputs: R only, nothing else is concatenated
    assert m.binary_head.in_features == m.d_model and m.issue_head.in_features == m.d_model


def test_g4a1_the_heads_are_the_only_readers_of_R():
    """No parameter of the context stack feeds a head directly: the heads' input is health_norm only."""
    m = small()
    params = {id(p) for p in m.binary_head.parameters()} | {id(p) for p in m.issue_head.parameters()}
    ctx = {id(p) for mod in (m.ctx_in, m.ctx_blocks, m.ctx_norm, m.ctx_proj) for p in mod.parameters()}
    assert not (params & ctx)


# ---------------------------------------------------------------------------------------------- G4A.2
def test_g4a2_no_operational_channel_in_the_raw_health_input():
    m = small()
    inp = make_inputs([10, 8])
    raw = m.health_raw_input(inp)
    c_h = SIZES["monitoring"] + SIZES["mixed"]
    assert raw.shape[-1] == 2 * c_h
    alt = dict(inp)
    alt["x_operational"] = inp["x_operational"] + 3.0
    alt["m_operational"] = ~inp["m_operational"]
    assert torch.equal(m.health_raw_input(alt), raw)  # the operational channels do not change the raw health input
    assert m.config["health_raw_groups"] == ["monitoring", "mixed"] and "operational" not in m.config["health_raw_groups"]


def test_g4a2_the_config_check_stops_an_operational_group(monkeypatch):
    monkeypatch.setattr(fs, "HEALTH_GROUPS", ("monitoring", "operational"))
    with pytest.raises(ValueError, match="operational"):
        fs.FleetState(SIZES, backend="ref")


def test_g4a2_real_channel_file_operational_indices_are_not_in_the_health_input():
    from data.ngafid import load_channels

    _, groups = load_channels()
    health = {i for g in fs.HEALTH_GROUPS for i in groups[g]}
    assert not (health & set(groups["operational"])) and set(groups) == set(GROUP_ORDER)


# ---------------------------------------------------------------------------------------------- G4A.3
def test_g4a3_parallel_equals_step_for_the_full_model(rel_err, constants):
    tol = constants["TOL_REL_EQUIV"]
    m = randomize(small())
    lengths = [18, 7, 12]
    inp = make_inputs(lengths)
    with torch.no_grad():
        h_par, mask = m.encode(inp)
        out_par = m(inp)
        h_str, out_str = m.run_stream(inp)
    for i, n in enumerate(lengths):  # compare the valid steps
        assert rel_err(h_str[i, :n], h_par[i, :n]) <= tol
    assert rel_err(out_str["R"], out_par["R"]) <= tol
    assert rel_err(out_str["binary_logit"], out_par["binary_logit"]) <= tol
    assert rel_err(out_str["issue_logits"], out_par["issue_logits"]) <= tol


def test_g4a3_the_check_can_fail(rel_err):
    """Break the step path on purpose. The comparison must see it."""
    m = randomize(small())
    inp = make_inputs([12, 12])
    with torch.no_grad():
        h_par, _ = m.encode(inp)
        m.health_blocks[1].mixer.x_proj.weight.mul_(3.0)  # the step path now has other weights than the earlier parallel run
        h_str, _ = m.run_stream(inp)
    assert rel_err(h_str, h_par) > 1e-3


def test_g4a3_running_R_equals_the_mean_of_the_prefix(rel_err):
    m = randomize(small())
    inp = make_inputs([15])
    with torch.no_grad():
        h, _ = m.encode(inp)
        state = m.init_state(1)
        for t in range(15):
            row = {k: v[:, t] for k, v in inp.items() if k.startswith(("x_", "m_"))}
            out, state = m.step(row, state)
            assert rel_err(out["R"], h[:, : t + 1].mean(1)) <= 1e-4


def test_stream_ignores_padded_steps_in_R():
    m = randomize(small())
    inp = make_inputs([6, 14])
    with torch.no_grad():
        _, out = m.run_stream(inp)
        h, _ = m.encode(inp)
    assert torch.allclose(out["R"][0], h[0, :6].mean(0), atol=1e-4)


def test_step_does_not_change_the_input_state():
    m = small()
    inp = make_inputs([4])
    st = m.init_state(1)
    st["sum"].add_(1.0)
    snap = [st["sum"].clone(), st["ctx"][0]["ssm"].clone(), st["health"][0]["conv"].clone()]
    row = {k: v[:, 0] for k, v in inp.items() if k.startswith(("x_", "m_"))}
    m.step(row, st)
    assert torch.equal(st["sum"], snap[0]) and torch.equal(st["ctx"][0]["ssm"], snap[1]) and torch.equal(st["health"][0]["conv"], snap[2])


@FUSED
def test_g4a3_fused_parallel_equals_reference_step(rel_err, constants):  # pragma: no cover. Laptop only.
    torch.manual_seed(0)
    m = fs.FleetState(SIZES, d_model=64, backend="fused").cuda().eval()
    inp = {k: v.cuda() for k, v in make_inputs([30, 21]).items()}
    with torch.no_grad():
        h_par, _ = m.encode(inp)
        h_str, _ = m.run_stream(inp)
    assert rel_err(h_str[0], h_par[0]) <= constants["TOL_REL_EQUIV"]
    assert rel_err(h_str[1, :21], h_par[1, :21]) <= constants["TOL_REL_EQUIV"]


# ---------------------------------------------------------------------------------------------- registry and G4A.4
def test_registry_has_A1_and_keeps_the_old_names():
    names = registry.model_names()
    assert {"A0", "A1", "InceptionTime"} <= set(names)
    m = registry.build_model("A1", dict(SIZES), backend="ref")
    assert isinstance(m, fs.FleetState) and m.d_model == 64 and m.config["l_c"] == 2 and m.config["l_h"] == 4


def test_A1_has_more_parameters_than_none_and_a_different_layout_than_A0():
    a1 = registry.build_model("A1", dict(SIZES), backend="ref")
    a0 = registry.build_model("A0", dict(SIZES), backend="ref")
    assert a1.n_params > 0 and a1.n_params != a0.n_params


def test_g4a4_A1_trains_100_steps_with_train_ngafid_and_the_loss_goes_down(tmp_path):
    from train import train_ngafid as tt

    torch.manual_seed(0)
    model = registry.build_model("A1", dict(GROUP_SIZES), backend="ref")
    cfg = tt.FitConfig(lr=3e-3, batch_size=16, seed=0, max_epochs=100, patience=5, precision="fp32", max_steps=100)
    res = tt.fit(model, SynthDS(n=64), None, make_groups(), cfg, tmp_path / "g4a4", device="cpu")
    losses = res["step_losses"]
    assert res["steps"] == 100 and res["stop_reason"] == "max_steps" and all(math.isfinite(v) for v in losses)
    assert np.mean(losses[-10:]) < np.mean(losses[:10])
