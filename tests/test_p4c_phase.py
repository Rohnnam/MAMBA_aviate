"""P4C. Tests of the phase-conditioned delta (models/ssm_block.py, models/fleetstate.py, model A3). CPU, 'ref' mixer.
The tests marked FUSED run on the GPU laptop only. They compare the fused phase mixer with the reference one."""
import pytest
import torch

from models import fleetstate as fs
from models import registry
from models.ssm_block import N_PHASES, RefMambaPhase, SSMBlock, mamba1_init_state, mamba1_step
from models.vanilla import RefMamba, fused_available
from tests.test_p3_models import SIZES, make_inputs
from tests.test_p4a_fleetstate import randomize
from train import p4_checks as chk

FUSED = pytest.mark.skipif(not fused_available(), reason="needs mamba_ssm and CUDA (laptop only)")


def set_phase_bias(model, seed=1, scale=0.5):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n.endswith("dt_phase"):
                p.copy_(scale * torch.randn(p.shape, generator=g))
    return model


def a3(w=6, d=32, seed=0, after=(2, 4), phase_delta=True):
    torch.manual_seed(seed)
    return fs.FleetState(SIZES, d_model=d, backend="ref", swa_after=after, swa_window=w, swa_heads=4, name="A3", phase_delta=phase_delta).eval()


def phases(b, t, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, N_PHASES, (b, t), generator=g)


# ---------------------------------------------------------------------------------------------- the mixer
def test_dt_phase_starts_at_zero_with_the_right_shape():
    m = RefMambaPhase(32, n_phases=6)
    assert m.dt_phase.shape == (6, m.d_inner) and float(m.dt_phase.abs().sum()) == 0.0


def test_with_zero_bias_the_phase_mixer_equals_the_plain_mixer(rel_err):
    torch.manual_seed(0)
    plain = RefMamba(32).eval()
    ph = RefMambaPhase(32).eval()
    ph.load_state_dict(plain.state_dict(), strict=False)
    x = torch.randn(2, 25, 32)
    with torch.no_grad():
        assert rel_err(ph(x, phases(2, 25)), plain(x)) <= 1e-6
        assert rel_err(ph(x, None), plain(x)) <= 1e-6


def test_a_nonzero_bias_changes_the_output_only_where_the_phase_is_used(rel_err):
    torch.manual_seed(0)
    m = RefMambaPhase(32).eval()
    x = torch.randn(1, 20, 32)
    ph = torch.zeros(1, 20, dtype=torch.long)
    ph[:, 12:] = 3
    with torch.no_grad():
        base = m(x, ph)
        m.dt_phase[3].add_(1.0)  # phase 3 only
        new = m(x, ph)
    assert torch.equal(base[:, :12], new[:, :12])  # causal and the phase of these steps is 0
    assert rel_err(new[:, 12:], base[:, 12:]) > 1e-3


def test_the_bias_is_added_before_the_softplus_to_the_pre_activation():
    """delta = softplus(dt_proj(x) + bias + e_p). Check with the reference formula of one step."""
    torch.manual_seed(0)
    m = RefMambaPhase(16).eval()
    with torch.no_grad():
        m.dt_phase[2].copy_(torch.linspace(-1, 1, m.d_inner))
        x = torch.randn(3, 16)
        st = mamba1_init_state(m, 3)
        y_a, _ = mamba1_step(m, x, st, phase=torch.full((3,), 2))
        # the same thing done by moving e_2 into the dt_proj bias of a plain mixer
        plain = RefMamba(16).eval()
        plain.load_state_dict(m.state_dict(), strict=False)
        plain.dt_proj.bias.add_(m.dt_phase[2])
        y_b, _ = mamba1_step(plain, x, mamba1_init_state(plain, 3))
    assert torch.allclose(y_a, y_b, atol=1e-5)


def test_block_step_equals_parallel_with_phase(rel_err):
    torch.manual_seed(0)
    blk = SSMBlock(32, 16, 4, 2, "ref", n_phases=6).eval()
    with torch.no_grad():
        blk.mixer.dt_phase.copy_(0.7 * torch.randn_like(blk.mixer.dt_phase))
    x = torch.randn(3, 22, 32)
    ph = phases(3, 22)
    with torch.no_grad():
        full = blk(x, ph)
        st = blk.init_state(3)
        ys = []
        for t in range(22):
            y, st = blk.step(x[:, t], st, ph[:, t])
            ys.append(y)
    assert rel_err(torch.stack(ys, 1), full) <= 1e-3


def test_phase_out_of_range_is_an_error():
    blk = SSMBlock(32, 16, 4, 2, "ref", n_phases=6).eval()
    with pytest.raises(IndexError):
        blk(torch.randn(1, 5, 32), torch.full((1, 5), 6))


# ---------------------------------------------------------------------------------------------- the model A3
def test_every_block_of_both_stacks_has_a_phase_table_and_the_swa_layers_do_not():
    m = a3()
    names = [n for n, _ in m.named_parameters() if n.endswith("dt_phase")]
    assert len(names) == 2 + 4 and all(n.startswith(("ctx_blocks", "health_blocks")) for n in names)
    assert not any("swa" in n for n in names) and m.config["phase_delta"] is True and m.config["n_phases"] == 6


def test_A2_is_unchanged_by_the_phase_option():
    m = a3(phase_delta=False)
    assert not any(n.endswith("dt_phase") for n, _ in m.named_parameters()) and m.config["phase_delta"] is False and m.config["n_phases"] == 0
    inp = make_inputs([10])
    del inp["phase"]  # A2 does not read the phase
    with torch.no_grad():
        m(inp)


def test_the_phase_model_needs_the_phase_input():
    m = a3()
    inp = make_inputs([10])
    del inp["phase"]
    with pytest.raises(KeyError):
        m(inp)


@pytest.mark.parametrize("w,lengths", [(6, [20, 7, 13]), (4, [18])])
def test_g4c1_parallel_equals_step_with_phase_input(w, lengths, rel_err, constants):
    tol = constants["TOL_REL_EQUIV"]
    m = set_phase_bias(randomize(a3(w=w)))
    inp = make_inputs(lengths)
    with torch.no_grad():
        h_par, _ = m.encode(inp)
        out_par = m(inp)
        h_str, out_str = m.run_stream(inp)
    for i, n in enumerate(lengths):
        assert rel_err(h_str[i, :n], h_par[i, :n]) <= tol
    for k in ("R", "binary_logit", "issue_logits"):
        assert rel_err(out_str[k], out_par[k]) <= tol


def test_g4c1_is_not_vacuous_the_bias_changes_the_output(rel_err):
    m = randomize(a3())
    inp = make_inputs([20, 14])
    with torch.no_grad():
        h0, _ = m.encode(inp)
        set_phase_bias(m)
        h1, _ = m.encode(inp)
    assert rel_err(h1, h0) > 1e-3


def test_g4c1_the_check_can_fail_when_the_step_ignores_the_phase(monkeypatch, rel_err):
    m = set_phase_bias(randomize(a3()))
    inp = make_inputs([16, 16])
    orig = SSMBlock.step
    monkeypatch.setattr(SSMBlock, "step", lambda self, x_t, state, phase=None: orig(self, x_t, state, None))
    with torch.no_grad():
        h_par, _ = m.encode(inp)
        h_str, _ = m.run_stream(inp)
    assert rel_err(h_str, h_par) > 1e-3


def test_g4c1_the_check_can_fail_when_the_parallel_path_ignores_the_phase(monkeypatch, rel_err):
    m = set_phase_bias(randomize(a3()))
    inp = make_inputs([16, 16])
    orig = RefMambaPhase.forward
    monkeypatch.setattr(RefMambaPhase, "forward", lambda self, x, phase=None: orig(self, x, None))
    with torch.no_grad():
        h_par, _ = m.encode(inp)
        h_str, _ = m.run_stream(inp)
    assert rel_err(h_str, h_par) > 1e-3


def test_g4c2_every_phase_table_gets_a_nonzero_gradient_after_one_backward_pass():
    m = randomize(a3()).train()
    for p in m.parameters():
        p.grad = None
    inp = make_inputs([24, 17, 20], seed=3)
    out = m(inp)
    (out["binary_logit"].sum() + out["issue_logits"].sum()).backward()
    for n, p in m.named_parameters():
        if n.endswith("dt_phase"):
            assert p.grad is not None and torch.isfinite(p.grad).all() and float(p.grad.abs().sum()) > 0.0, n
            used = torch.unique(inp["phase"][inp["length_mask"]])
            unused = [i for i in range(N_PHASES) if i not in used.tolist()]
            assert all(float(p.grad[i].abs().sum()) == 0.0 for i in unused)  # a phase that does not occur gets no gradient
            assert all(float(p.grad[i].abs().sum()) > 0.0 for i in used.tolist())


def test_g4c3_with_zero_bias_A3_equals_A2_with_the_same_seed(rel_err, constants):
    tol = constants["TOL_REL_EQUIV"]
    m2 = a3(phase_delta=False, seed=5)
    m3 = a3(phase_delta=True, seed=5)
    p2, p3 = dict(m2.named_parameters()), dict(m3.named_parameters())
    assert set(p3) - set(p2) == {n for n in p3 if n.endswith("dt_phase")}
    assert all(torch.equal(p2[n], p3[n]) for n in p2)  # the same seed gives the same weights
    inp = make_inputs([19, 11])
    with torch.no_grad():
        h2, _ = m2.encode(inp)
        h3, _ = m3.encode(inp)
        o2, o3 = m2(inp), m3(inp)
    assert rel_err(h3, h2) <= tol
    for k in ("R", "binary_logit", "issue_logits"):
        assert rel_err(o3[k], o2[k]) <= tol


def test_g4c3_loading_the_weights_of_A2_into_A3_gives_the_same_output(rel_err, constants):
    m2 = randomize(a3(phase_delta=False, seed=2))
    m3 = a3(phase_delta=True, seed=9)
    missing, unexpected = m3.load_state_dict(m2.state_dict(), strict=False)
    assert not unexpected and all(k.endswith("dt_phase") for k in missing) and len(missing) == 6
    inp = make_inputs([15, 21])
    with torch.no_grad():
        assert rel_err(m3(inp)["R"], m2(inp)["R"]) <= constants["TOL_REL_EQUIV"]


def test_registry_has_A3():
    assert {"A0", "A1", "A2", "A3", "InceptionTime"} <= set(registry.model_names())
    m3 = registry.build_model("A3", dict(SIZES), backend="ref")
    m2 = registry.build_model("A2", dict(SIZES), backend="ref")
    assert m3.config["phase_delta"] and m3.config["swa_after"] == [2, 4] and m3.config["model"] == "A3"
    d_inner = 2 * m3.d_model
    assert m3.n_params - m2.n_params == (2 + 4) * N_PHASES * d_inner


def test_A3_trains_one_step_and_the_phase_tables_move(tmp_path):
    from tests.p3_synth import GROUP_SIZES, SynthDS, make_groups
    from train import train_ngafid as tt

    torch.manual_seed(0)
    model = registry.build_model("A3", dict(GROUP_SIZES), backend="ref")
    cfg = tt.FitConfig(lr=3e-3, batch_size=16, seed=0, max_epochs=100, patience=5, precision="fp32", max_steps=20)
    res = tt.fit(model, SynthDS(n=32), None, make_groups(), cfg, tmp_path / "a3", device="cpu")
    assert res["steps"] == 20 and all(torch.isfinite(torch.tensor(res["step_losses"])))
    assert any(float(p.abs().sum()) > 0 for n, p in model.named_parameters() if n.endswith("dt_phase"))


def test_check_functions_for_g4c(constants):
    tol = constants["TOL_REL_EQUIV"]
    m = a3()
    flights = [make_inputs([14], seed=1), make_inputs([9], seed=2)]
    r1 = chk.check_g4c1(m, flights, tol)
    assert r1["pass"] and r1["effect_over_worst_error"] > 100 and r1["n_flights"] == 2 and r1["e_p_sd"] == 2.0
    r2 = chk.check_g4c2(a3(), make_inputs([20, 13, 18], seed=4))
    assert r2["pass"] and r2["n_tables"] == 6
    r3 = chk.check_g4c3(a3(phase_delta=False, seed=3), a3(phase_delta=True, seed=3), flights, tol)
    assert r3["pass"] and r3["weights_equal"]


def test_check_g4c3_fails_when_the_weights_differ_or_the_bias_is_on(constants):
    tol = constants["TOL_REL_EQUIV"]
    flights = [make_inputs([14], seed=1)]
    r = chk.check_g4c3(a3(phase_delta=False, seed=3), set_phase_bias(a3(phase_delta=True, seed=3)), flights, tol)
    assert not r["pass"]


def test_check_g4c2_fails_without_a_gradient():
    m = a3()
    for n, p in m.named_parameters():
        if n.endswith("dt_phase"):
            p.requires_grad_(False)
    assert not chk.check_g4c2(m, make_inputs([20, 13], seed=4))["pass"]


# ---------------------------------------------------------------------------------------------- the fused phase mixer (laptop)
@FUSED
def test_fused_phase_mixer_with_zero_bias_equals_the_original_fast_path(rel_err):  # pragma: no cover. Laptop only.
    from models.ssm_block import fused_phase_class

    torch.manual_seed(0)
    m = fused_phase_class()(32, n_phases=6).cuda().eval()
    x = torch.randn(2, 300, 32, device="cuda")
    ph = phases(2, 300).cuda()
    with torch.no_grad():
        assert rel_err(m(x, ph), m(x)) <= 1e-4  # custom path against mamba_inner_fn


@FUSED
def test_fused_phase_mixer_equals_the_reference_mixer_with_a_nonzero_bias(rel_err):  # pragma: no cover. Laptop only.
    from models.ssm_block import fused_phase_class

    torch.manual_seed(0)
    f = fused_phase_class()(32, n_phases=6).cuda().eval()
    with torch.no_grad():
        f.dt_phase.copy_(0.7 * torch.randn_like(f.dt_phase))
    r = RefMambaPhase(32, n_phases=6).cuda().eval()
    r.load_state_dict(f.state_dict())
    x = torch.randn(2, 200, 32, device="cuda")
    ph = phases(2, 200).cuda()
    with torch.no_grad():
        assert rel_err(f(x, ph), r(x, ph)) <= 1e-3


@FUSED
def test_fused_phase_mixer_step_equals_parallel(rel_err):  # pragma: no cover. Laptop only.
    from models.ssm_block import fused_phase_class

    torch.manual_seed(0)
    blk = SSMBlock(32, 16, 4, 2, "fused", n_phases=6).cuda().eval()
    with torch.no_grad():
        blk.mixer.dt_phase.copy_(0.7 * torch.randn_like(blk.mixer.dt_phase))
    x = torch.randn(2, 120, 32, device="cuda")
    ph = phases(2, 120).cuda()
    with torch.no_grad():
        full = blk(x, ph)
        st = blk.init_state(2)
        ys = []
        for t in range(120):
            y, st = blk.step(x[:, t], st, ph[:, t])
            ys.append(y)
    assert rel_err(torch.stack(ys, 1), full) <= 1e-3


@FUSED
def test_fused_phase_mixer_gradient_and_bf16(rel_err):  # pragma: no cover. Laptop only.
    from models.ssm_block import fused_phase_class

    torch.manual_seed(0)
    m = fused_phase_class()(32, n_phases=6).cuda().train()
    x = torch.randn(2, 200, 32, device="cuda", requires_grad=True)
    ph = phases(2, 200).cuda()
    m(x, ph).sum().backward()
    assert m.dt_phase.grad is not None and float(m.dt_phase.grad.abs().sum()) > 0
    m.zero_grad()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y = m(x, ph)
    y.float().sum().backward()
    assert torch.isfinite(y.float()).all() and m.dt_phase.grad is not None and float(m.dt_phase.grad.abs().sum()) > 0


def test_check_g4c1_fails_when_e_p_has_no_effect(monkeypatch, constants):
    """If the bias did nothing (both paths ignore it), parallel equals step, but the check must still fail."""
    m = a3()
    monkeypatch.setattr(chk, "E_P_SD", 0.0)
    r = chk.check_g4c1(m, [make_inputs([14], seed=1)], constants["TOL_REL_EQUIV"], scale=0.0)
    assert not r["pass"] and r["effect_rel_err"] == 0.0
