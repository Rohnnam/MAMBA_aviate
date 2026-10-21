"""P4D. Tests of the Mamba-2 option (models/ssm_block.py, models/fleetstate.py, models "A2_mamba2" and "A3_mamba2"). CPU, 'ref' mixer.
The tests marked FUSED run on the GPU laptop only. They compare the fused Mamba-2 with the reference one."""
import pytest
import torch

from models import fleetstate as fs
from models import registry
from models.ssm_block import (
    MAMBA2_D_STATE, MAMBA2_HEADDIM, N_PHASES, RefMamba2, SSMBlock, mamba2_init_state, mamba2_step,
)
from models.vanilla import fused_available
from tests.test_p3_models import SIZES, make_inputs
from tests.test_p4a_fleetstate import randomize
from tests.test_p4c_phase import phases, set_phase_bias
from train import p4_checks as chk

FUSED = pytest.mark.skipif(not fused_available(), reason="needs mamba_ssm and CUDA (laptop only)")


def m2(w=6, d=32, seed=0, after=(2, 4), phase_delta=True, d_state=16, headdim=16):
    torch.manual_seed(seed)
    return fs.FleetState(SIZES, d_model=d, backend="ref", swa_after=after, swa_window=w, swa_heads=4, name="X", phase_delta=phase_delta,
                         ssm="mamba2", d_state=d_state, headdim=headdim).eval()


# ---------------------------------------------------------------------------------------------- the mixer
@pytest.mark.parametrize("d_model,in_proj,conv,heads", [(64, 392, 256, 8), (128, 656, 384, 16)])
def test_shapes_equal_those_of_mamba_ssm_Mamba2(d_model, in_proj, conv, heads):
    """The shapes below are printed by the P4D probe for mamba_ssm.Mamba2 (headdim 16, d_state 64)."""
    m = RefMamba2(d_model, d_state=64, headdim=16)
    shapes = {n: tuple(p.shape) for n, p in m.named_parameters()}
    assert shapes == {"in_proj.weight": (in_proj, d_model), "conv1d.weight": (conv, 1, 4), "conv1d.bias": (conv,), "dt_bias": (heads,),
                      "A_log": (heads,), "D": (heads,), "norm.weight": (2 * d_model,), "out_proj.weight": (d_model, 2 * d_model)}
    assert m.nheads == heads


def test_dt_phase_has_one_entry_per_head_and_starts_at_zero():
    m = RefMamba2(64, d_state=64, headdim=16, n_phases=6)
    assert m.dt_phase.shape == (6, 8) and float(m.dt_phase.abs().sum()) == 0.0


def test_the_defaults_are_the_decided_sizes():
    assert (MAMBA2_HEADDIM, MAMBA2_D_STATE) == (16, 64)
    m = RefMamba2(64)
    assert m.headdim == 16 and m.d_state == 64


def test_headdim_must_divide_d_inner():
    with pytest.raises(ValueError):
        RefMamba2(20, headdim=16)


@pytest.mark.parametrize("length", [1, 5, 64, 150])
def test_block_step_equals_parallel_without_phase(length, rel_err):
    torch.manual_seed(0)
    blk = randomize(SSMBlock(32, 16, 4, 2, "ref", ssm="mamba2")).eval()
    x = torch.randn(3, length, 32)
    with torch.no_grad():
        full = blk(x)
        st = blk.init_state(3)
        ys = []
        for t in range(length):
            y, st = blk.step(x[:, t], st)
            ys.append(y)
    assert rel_err(torch.stack(ys, 1), full) <= 1e-3


@pytest.mark.parametrize("length", [7, 70, 150])
def test_block_step_equals_parallel_with_phase(length, rel_err):
    torch.manual_seed(0)
    blk = randomize(SSMBlock(32, 16, 4, 2, "ref", n_phases=6, ssm="mamba2")).eval()
    with torch.no_grad():
        blk.mixer.dt_phase.copy_(0.7 * torch.randn_like(blk.mixer.dt_phase))
    x = torch.randn(3, length, 32)
    ph = phases(3, length)
    with torch.no_grad():
        full = blk(x, ph)
        st = blk.init_state(3)
        ys = []
        for t in range(length):
            y, st = blk.step(x[:, t], st, ph[:, t])
            ys.append(y)
    assert rel_err(torch.stack(ys, 1), full) <= 1e-3


def test_with_zero_bias_the_phase_mixer_equals_the_plain_mixer(rel_err):
    torch.manual_seed(0)
    plain = randomize(RefMamba2(32, d_state=16)).eval()
    ph = RefMamba2(32, d_state=16, n_phases=6).eval()
    ph.load_state_dict(plain.state_dict(), strict=False)
    x = torch.randn(2, 25, 32)
    with torch.no_grad():
        assert rel_err(ph(x, phases(2, 25)), plain(x)) <= 1e-6
        assert rel_err(ph(x, None), plain(x)) <= 1e-6


def test_the_bias_is_added_to_dt_before_dt_bias_and_the_softplus(rel_err):
    """One phase for every step with e_p = v is the same as moving v into dt_bias of the plain mixer."""
    torch.manual_seed(0)
    m = randomize(RefMamba2(32, d_state=16, n_phases=6)).eval()
    with torch.no_grad():
        m.dt_phase[3].copy_(torch.linspace(-1, 1, m.nheads))
        plain = RefMamba2(32, d_state=16).eval()
        plain.load_state_dict(m.state_dict(), strict=False)
        plain.dt_bias.add_(m.dt_phase[3])
        x = torch.randn(2, 40, 32)
        a = m(x, torch.full((2, 40), 3))
        b = plain(x)
        assert rel_err(a, b) <= 1e-5
        st = mamba2_init_state(m, 2)
        y_a, _ = mamba2_step(m, x[:, 0], st, phase=torch.full((2,), 3))
        y_b, _ = mamba2_step(plain, x[:, 0], mamba2_init_state(plain, 2))
    assert torch.allclose(y_a, y_b, atol=1e-5)


def test_a_nonzero_bias_changes_the_output_only_where_the_phase_is_used(rel_err):
    torch.manual_seed(0)
    m = RefMamba2(32, d_state=16, n_phases=6).eval()
    x = torch.randn(1, 20, 32)
    ph = torch.zeros(1, 20, dtype=torch.long)
    ph[:, 12:] = 3
    with torch.no_grad():
        base = m(x, ph)
        m.dt_phase[3].add_(1.0)
        new = m(x, ph)
    assert torch.equal(base[:, :12], new[:, :12])
    assert rel_err(new[:, 12:], base[:, 12:]) > 1e-3


def test_phase_out_of_range_is_an_error():
    blk = SSMBlock(32, 16, 4, 2, "ref", n_phases=6, ssm="mamba2").eval()
    with pytest.raises(IndexError):
        blk(torch.randn(1, 5, 32), torch.full((1, 5), 6))


def test_the_step_does_not_change_its_input_state():
    blk = randomize(SSMBlock(32, 16, 4, 2, "ref", ssm="mamba2")).eval()
    st = blk.init_state(2)
    st["ssm"].add_(0.3)
    before = {k: v.clone() for k, v in st.items()}
    blk.step(torch.randn(2, 32), st)
    assert all(torch.equal(before[k], st[k]) for k in st)


def test_state_shapes_and_size():
    blk = SSMBlock(64, 64, 4, 2, "ref", ssm="mamba2")
    st = blk.init_state(3)
    assert st["conv"].shape == (3, 256, 3) and st["ssm"].shape == (3, 8, 16, 64) and st["ssm"].dtype == torch.float32
    # the size does not depend on the flight length: only these two tensors per block
    assert sum(v[0].numel() for v in st.values()) == 256 * 3 + 8 * 16 * 64


def test_unknown_ssm_is_an_error():
    with pytest.raises(ValueError):
        SSMBlock(32, 16, 4, 2, "ref", ssm="mamba3")
    with pytest.raises(ValueError):
        fs.FleetState(SIZES, backend="ref", ssm="s4")


# ---------------------------------------------------------------------------------------------- the model
def test_mamba1_is_the_default_and_unchanged():
    m = fs.FleetState(SIZES, d_model=32, backend="ref")
    assert m.config["ssm"] == "mamba1" and m.config["headdim"] is None
    assert all(b.ssm == "mamba1" for b in list(m.ctx_blocks) + list(m.health_blocks))


@pytest.mark.parametrize("w,lengths", [(6, [20, 7, 13]), (4, [18])])
def test_g4d1_parallel_equals_step_with_all_components(w, lengths, rel_err, constants):
    tol = constants["TOL_REL_EQUIV"]
    m = set_phase_bias(randomize(m2(w=w)))
    inp = make_inputs(lengths)
    with torch.no_grad():
        h_par, _ = m.encode(inp)
        out_par = m(inp)
        h_str, out_str = m.run_stream(inp)
    for i, n in enumerate(lengths):
        assert rel_err(h_str[i, :n], h_par[i, :n]) <= tol
    for k in ("R", "binary_logit", "issue_logits"):
        assert rel_err(out_str[k], out_par[k]) <= tol


def test_g4d1_the_check_can_fail_when_the_step_ignores_the_phase(monkeypatch, rel_err):
    m = set_phase_bias(randomize(m2()))
    inp = make_inputs([16, 16])
    orig = SSMBlock.step
    monkeypatch.setattr(SSMBlock, "step", lambda self, x_t, state, phase=None: orig(self, x_t, state, None))
    with torch.no_grad():
        h_par, _ = m.encode(inp)
        h_str, _ = m.run_stream(inp)
    assert rel_err(h_str, h_par) > 1e-3


def test_g4d1_the_check_can_fail_when_the_parallel_path_ignores_the_phase(monkeypatch, rel_err):
    m = set_phase_bias(randomize(m2()))
    inp = make_inputs([16, 16])
    orig = RefMamba2.forward
    monkeypatch.setattr(RefMamba2, "forward", lambda self, u, phase=None: orig(self, u, None))
    with torch.no_grad():
        h_par, _ = m.encode(inp)
        h_str, _ = m.run_stream(inp)
    assert rel_err(h_str, h_par) > 1e-3


def test_g4d1_the_check_can_fail_when_the_step_conv_state_is_wrong(monkeypatch, rel_err):
    """A step path that never updates its conv state must be caught."""
    m = randomize(m2())
    inp = make_inputs([18, 18])
    import models.ssm_block as sb

    orig = sb.mamba2_step

    def broken(mixer, x_t, state, phase=None):
        y, new = orig(mixer, x_t, state, phase)
        return y, {"conv": state["conv"], "ssm": new["ssm"]}

    monkeypatch.setattr(sb, "mamba2_step", broken)
    with torch.no_grad():
        h_par, _ = m.encode(inp)
        h_str, _ = m.run_stream(inp)
    assert rel_err(h_str, h_par) > 1e-3


def test_every_block_has_a_phase_table_of_size_nheads():
    m = m2(d=64, d_state=64)
    tables = {n: tuple(p.shape) for n, p in m.named_parameters() if n.endswith("dt_phase")}
    assert len(tables) == 6 and set(tables.values()) == {(6, 8)}
    m128 = m2(d=128, d_state=64)
    assert {tuple(p.shape) for n, p in m128.named_parameters() if n.endswith("dt_phase")} == {(6, 16)}


def test_g4d3_with_zero_bias_A3_mamba2_equals_A2_mamba2_with_the_same_seed(rel_err, constants):
    tol = constants["TOL_REL_EQUIV"]
    a2, a3 = m2(phase_delta=False, seed=5), m2(phase_delta=True, seed=5)
    p2, p3 = dict(a2.named_parameters()), dict(a3.named_parameters())
    assert set(p3) - set(p2) == {n for n in p3 if n.endswith("dt_phase")}
    assert all(torch.equal(p2[n], p3[n]) for n in p2)
    inp = make_inputs([19, 11])
    with torch.no_grad():
        h2, _ = a2.encode(inp)
        h3, _ = a3.encode(inp)
        o2, o3 = a2(inp), a3(inp)
    assert rel_err(h3, h2) <= tol
    for k in ("R", "binary_logit", "issue_logits"):
        assert rel_err(o3[k], o2[k]) <= tol


def test_registry_has_the_mamba2_models():
    assert {"A0", "A1", "A2", "A3", "A2_mamba2", "A3_mamba2", "InceptionTime"} <= set(registry.model_names())
    a3m = registry.build_model("A3_mamba2", dict(SIZES), backend="ref")
    a2m = registry.build_model("A2_mamba2", dict(SIZES), backend="ref")
    assert a3m.config["ssm"] == "mamba2" and a3m.config["phase_delta"] and a3m.config["d_state"] == 64 and a3m.config["headdim"] == 16
    assert a2m.config["ssm"] == "mamba2" and not a2m.config["phase_delta"] and a2m.config["swa_after"] == [2, 4]
    assert a3m.n_params - a2m.n_params == (2 + 4) * N_PHASES * 8  # 8 heads at d_model 64


def test_A3_mamba2_trains_and_the_phase_tables_move(tmp_path):
    from tests.p3_synth import GROUP_SIZES, SynthDS, make_groups
    from train import train_ngafid as tt

    torch.manual_seed(0)
    model = registry.build_model("A3_mamba2", dict(GROUP_SIZES), backend="ref")
    cfg = tt.FitConfig(lr=3e-3, batch_size=16, seed=0, max_epochs=100, patience=5, precision="fp32", max_steps=20)
    res = tt.fit(model, SynthDS(n=32), None, make_groups(), cfg, tmp_path / "a3m2", device="cpu")
    assert res["steps"] == 20 and all(torch.isfinite(torch.tensor(res["step_losses"])))
    assert any(float(p.abs().sum()) > 0 for n, p in model.named_parameters() if n.endswith("dt_phase"))


# ---------------------------------------------------------------------------------------------- check functions
def test_check_functions_for_g4d(constants):
    tol = constants["TOL_REL_EQUIV"]
    m = m2()
    flights = [make_inputs([14], seed=1), make_inputs([9], seed=2)]
    r1 = chk.check_g4d1(m, flights, tol)
    assert r1["pass"] and r1["effect_over_worst_error"] > 100 and r1["n_flights"] == 2
    r2 = chk.check_g4d2(m2(), make_inputs([20, 13, 18], seed=4))
    assert r2["pass"] and r2["shapes_ok"] and r2["nheads"] == 4 and r2["n_tables"] == 6  # d_inner 64 / headdim 16
    r3 = chk.check_g4d3(m2(phase_delta=False, seed=3), m2(phase_delta=True, seed=3), flights, tol)
    assert r3["pass"] and r3["weights_equal"]


def test_check_g4d2_fails_for_a_mamba1_model_and_without_a_gradient():
    m1 = fs.FleetState(SIZES, d_model=32, backend="ref", phase_delta=True).eval()
    assert not chk.check_g4d2(m1, make_inputs([20, 13], seed=4))["pass"]
    m = m2()
    for n, p in m.named_parameters():
        if n.endswith("dt_phase"):
            p.requires_grad_(False)
    assert not chk.check_g4d2(m, make_inputs([20, 13], seed=4))["pass"]


def test_check_g4d3_fails_when_the_bias_is_on(constants):
    r = chk.check_g4d3(m2(phase_delta=False, seed=3), set_phase_bias(m2(phase_delta=True, seed=3)), [make_inputs([14], seed=1)],
                       constants["TOL_REL_EQUIV"])
    assert not r["pass"]


def test_check_g4d1_fails_when_e_p_has_no_effect(constants):
    r = chk.check_g4d1(m2(), [make_inputs([14], seed=1)], constants["TOL_REL_EQUIV"], scale=0.0)
    assert not r["pass"] and r["effect_rel_err"] == 0.0


def test_the_label_of_the_d_checks_is_in_the_log(constants):
    lines = []
    chk.check_g4d1(m2(), [make_inputs([9], seed=1)], constants["TOL_REL_EQUIV"], log=lines.append)
    chk.check_g4d3(m2(phase_delta=False), m2(phase_delta=True), [make_inputs([9], seed=1)], constants["TOL_REL_EQUIV"], log=lines.append)
    assert lines[0].startswith("G4D.1:") and lines[1].startswith("G4D.3:")


def test_g4d_needs_real_fp32_kernels():
    with pytest.raises(RuntimeError, match="TRITON_F32_DEFAULT"):
        chk.require_fp32_kernels({})
    with pytest.raises(RuntimeError):
        chk.require_fp32_kernels({"TRITON_F32_DEFAULT": "tf32"})
    chk.require_fp32_kernels({"TRITON_F32_DEFAULT": "ieee"})  # no error


def test_sub_d_refuses_to_run_without_ieee_kernels(monkeypatch, capsys):
    monkeypatch.delenv("TRITON_F32_DEFAULT", raising=False)
    assert chk.main(["--sub", "D"]) == 2
    assert "STOP" in capsys.readouterr().out
    with pytest.raises(RuntimeError):
        chk.run_sub_d()


# ---------------------------------------------------------------------------------------------- the fused Mamba-2 (laptop)
@FUSED
def test_fused_mamba2_has_the_same_weights_as_the_reference_with_the_same_seed():  # pragma: no cover. Laptop only.
    from models.ssm_block import make_mamba2_mixer

    torch.manual_seed(0)
    f = make_mamba2_mixer("fused", 64, 64, 4, 2, 16)
    torch.manual_seed(0)
    r = make_mamba2_mixer("ref", 64, 64, 4, 2, 16)
    sf, sr = f.state_dict(), r.state_dict()
    assert set(sf) == set(sr)
    for k in sf:
        assert sf[k].shape == sr[k].shape, k
        assert torch.equal(sf[k].cpu(), sr[k].cpu()), k


@FUSED
def test_fused_mamba2_equals_the_reference_mixer(rel_err):  # pragma: no cover. Laptop only.
    from models.ssm_block import make_mamba2_mixer

    torch.manual_seed(0)
    f = make_mamba2_mixer("fused", 64, 64, 4, 2, 16).cuda().eval()
    r = RefMamba2(64, d_state=64, headdim=16).cuda().eval()
    r.load_state_dict(f.state_dict())
    x = torch.randn(2, 300, 64, device="cuda")
    with torch.no_grad():
        assert rel_err(f(x), r(x)) <= 1e-3


@FUSED
def test_fused_mamba2_phase_with_zero_bias_equals_the_original_fast_path(rel_err):  # pragma: no cover. Laptop only.
    from models.ssm_block import fused_mamba2_phase_class

    torch.manual_seed(0)
    m = fused_mamba2_phase_class()(d_model=64, d_state=64, headdim=16, n_phases=6).cuda().eval()
    x = torch.randn(2, 300, 64, device="cuda")
    ph = phases(2, 300).cuda()
    with torch.no_grad():
        assert rel_err(m(x, ph), m(x)) <= 1e-4  # custom path against the fused mem-efficient kernel


@FUSED
def test_fused_mamba2_phase_equals_the_reference_mixer_with_a_nonzero_bias(rel_err):  # pragma: no cover. Laptop only.
    from models.ssm_block import fused_mamba2_phase_class

    torch.manual_seed(0)
    f = fused_mamba2_phase_class()(d_model=64, d_state=64, headdim=16, n_phases=6).cuda().eval()
    with torch.no_grad():
        f.dt_phase.copy_(0.7 * torch.randn_like(f.dt_phase))
    r = RefMamba2(64, d_state=64, headdim=16, n_phases=6).cuda().eval()
    r.load_state_dict(f.state_dict())
    x = torch.randn(2, 200, 64, device="cuda")
    ph = phases(2, 200).cuda()
    with torch.no_grad():
        assert rel_err(f(x, ph), r(x, ph)) <= 1e-3


@FUSED
def test_fused_mamba2_block_step_equals_parallel(rel_err):  # pragma: no cover. Laptop only.
    torch.manual_seed(0)
    blk = SSMBlock(64, 64, 4, 2, "fused", n_phases=6, ssm="mamba2").cuda().eval()
    with torch.no_grad():
        blk.mixer.dt_phase.copy_(0.7 * torch.randn_like(blk.mixer.dt_phase))
    x = torch.randn(2, 120, 64, device="cuda")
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
def test_fused_mamba2_phase_gradient_and_bf16():  # pragma: no cover. Laptop only.
    from models.ssm_block import fused_mamba2_phase_class

    torch.manual_seed(0)
    m = fused_mamba2_phase_class()(d_model=64, d_state=64, headdim=16, n_phases=6).cuda().train()
    x = torch.randn(2, 200, 64, device="cuda", requires_grad=True)
    ph = phases(2, 200).cuda()
    m(x, ph).sum().backward()
    assert m.dt_phase.grad is not None and float(m.dt_phase.grad.abs().sum()) > 0
    m.zero_grad()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y = m(x, ph)
    y.float().sum().backward()
    assert torch.isfinite(y.float()).all() and m.dt_phase.grad is not None and float(m.dt_phase.grad.abs().sum()) > 0
