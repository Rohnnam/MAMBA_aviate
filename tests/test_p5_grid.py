"""P5. Tests of models/grid.py, train/train_p5.py and the pure parts of train/p5_preflight.py. CPU, 'ref' mixer."""
import json

import pytest
import torch

import models.grid as grid
from models import registry
from models.registry import build_model, load_constants, model_names
from tests.test_p3_models import SIZES
from train import p5_preflight as pf


def same_weights(a, b):
    sa, sb = a.state_dict(), b.state_dict()
    return list(sa) == list(sb) and all(torch.equal(sa[k], sb[k]) for k in sa)


def build(name, seed=0):
    torch.manual_seed(seed)
    return build_model(name, SIZES, backend="ref")


def test_every_grid_combination_has_a_name():
    arch = load_constants()["architecture"]
    names = grid.grid_names()
    n_d, n_w = len(arch["D_MODEL_GRID"]), len(arch["SWA_W_GRID"])
    assert len(names) == len(set(names)) == 2 * n_d * (2 + 2 * n_w)  # A1, A1p, and A2, A3 for every window
    assert set(names) <= set(model_names())
    for d in arch["D_MODEL_GRID"]:
        for w in arch["SWA_W_GRID"]:
            for s in ("m1", "m2"):
                assert grid.grid_name("A3x", d, w, s) in model_names()


@pytest.mark.parametrize("grid_name,old", [("A1x_d64_m1", "A1"), ("A2x_d64_w128_m1", "A2"), ("A3x_d64_w128_m1", "A3"),
                                           ("A2x_d64_w128_m2", "A2_mamba2"), ("A3x_d64_w128_m2", "A3_mamba2")])
def test_the_start_values_build_the_models_of_p4(grid_name, old):
    a, b = build(grid_name), build(old)
    assert same_weights(a, b)
    ca, cb = dict(a.config), dict(b.config)
    ca.pop("model"), cb.pop("model")
    assert ca == cb


def test_the_values_of_a_name_are_in_the_config():
    m = build("A3x_d128_w512_m2")
    c = m.config
    assert (c["d_model"], c["swa_window"], c["ssm"], c["headdim"], c["phase_delta"], c["swa_after"], c["model"]) == (128, 512, "mamba2", 16, True, [2, 4], "A3x_d128_w512_m2")
    m = build("A2x_d128_w64_m1")
    assert (m.config["d_model"], m.config["swa_window"], m.config["phase_delta"], m.config["ssm"]) == (128, 64, False, "mamba1")
    m = build("A1x_d128_m1")
    assert not m.config["swa"] and not m.config["phase_delta"] and m.d_model == 128


def test_a1p_is_a1_with_phase_delta_and_no_swa():
    p, a = build("A1px_d64_m1", seed=3), build("A1x_d64_m1", seed=3)
    c = p.config
    assert (c["d_model"], c["phase_delta"], c["swa"], c["ssm"], c["model"]) == (64, True, False, "mamba1", "A1px_d64_m1")
    assert not any("swa" in n for n, _ in p.named_parameters()) and any(n.endswith("dt_phase") for n, _ in p.named_parameters())
    assert p.n_params > a.n_params and set(dict(a.named_parameters())) <= set(dict(p.named_parameters()))  # the phase tables are the only addition
    m2 = build("A1px_d64_m2")
    assert m2.config["ssm"] == "mamba2" and m2.config["phase_delta"]
    b3 = build("A3x_d64_w128_m1", seed=3)
    assert b3.n_params > p.n_params  # A3 = A1p + SWA


def test_a1p_step_mode_equals_parallel_mode_with_phase_input(rel_err, constants):
    """G4C.1 for the model of DEC-45 (phase-delta without SWA): the stream gives the same R as the parallel pass."""
    from tests.test_p3_models import make_inputs
    from tests.test_p4a_fleetstate import randomize
    from tests.test_p4c_phase import set_phase_bias

    tol = constants["TOL_REL_EQUIV"]
    m = set_phase_bias(randomize(build("A1px_d64_m1", seed=2))).eval()
    lengths = [20, 7, 13]
    inp = make_inputs(lengths)
    with torch.no_grad():
        h_par, _ = m.encode(inp)
        out_par = m(inp)
        h_str, out_str = m.run_stream(inp)
    for i, n in enumerate(lengths):
        assert rel_err(h_str[i, :n], h_par[i, :n]) <= tol
    for k in ("R", "binary_logit", "issue_logits"):
        assert rel_err(out_str[k], out_par[k]) <= tol


def test_models_are_different_when_the_name_is_different():
    assert build("A3x_d128_w128_m1").n_params > build("A3x_d64_w128_m1").n_params
    assert build("A3x_d64_w128_m2").n_params != build("A3x_d64_w128_m1").n_params
    a, b = build("A3x_d64_w64_m1"), build("A3x_d64_w512_m1")
    assert a.n_params == b.n_params and a.config["swa_window"] != b.config["swa_window"]  # the window is not a parameter count


def test_parse_name_roundtrip_and_errors():
    for n in grid.grid_names():
        base, d, w, s = grid.parse_name(n)
        assert grid.grid_name(base, d, w, s) == n
    for bad in ("A3x_d64_m1", "A1x_d64_w128_m1", "A1px_d64_w128_m1", "A1px_64_m1", "A3x_64_w128_m1", "A3x_d64_w128_m3", "B3x_d64_w128_m1", "A3x_d64_w128", ""):
        with pytest.raises(ValueError):
            grid.parse_name(bad)
    with pytest.raises(KeyError):
        build_model("A3x_d64_w100_m1", SIZES, backend="ref")  # a window that is not in the grid has no name


def test_register_all_does_not_change_existing_names():
    before = dict(registry._BUILDERS)
    grid.register_all()
    assert registry._BUILDERS == before and "A0" in before and "A3" in before


def test_train_p5_registers_the_grid_and_uses_the_locked_main():
    import train.train_ngafid as tt
    import train.train_p5 as p5

    assert p5.main is tt.main
    assert "A3x_d64_w128_m1" in model_names()


# ---------------------------------------------------------------------------------------------- preflight, pure parts
def test_epoch_seconds():
    assert pf.epoch_seconds(0.5, 100, 16, 0.1, 40) == 7 * 0.5 + 3 * 0.1


def test_mean_a0_epochs(tmp_path):
    assert pf.mean_a0_epochs(tmp_path) is None
    for f, e in enumerate((20, 30, 25, 29)):
        d = tmp_path / f"A0_dev{f}_s0"
        d.mkdir()
        (d / "metrics.json").write_text(json.dumps({"epochs_run": e}))
    assert pf.mean_a0_epochs(tmp_path) == 26.0
    (tmp_path / "A0_dev3_s0" / "metrics.json").unlink()
    assert pf.mean_a0_epochs(tmp_path) is None  # four runs or nothing


def test_projection_counts_are_the_runs_of_section_8():
    assert sum(pf.F_RUNS.values()) + sum(pf.M2_RUNS.values()) + sum(pf.A0_RUNS.values()) == 81 - 16  # P5 to P10 NGAFID runs
    p = pf.project(2.0, 1.0, 3.0, 0.8, p3_hours=14.44, ncmapss=10.0)
    assert p["runs"] == {"F": 56, "mamba2": 1, "A0": 8}
    assert p["conservative_p5_to_p10_hours"] == pytest.approx(56 * 2.0 + 3.0 + 8 * 0.8)
    assert p["expected_p5_to_p10_hours"] == pytest.approx(56 * 1.0 + 3.0 + 8 * 0.8)
    assert p["conservative_total"] == pytest.approx(p["conservative_p5_to_p10_hours"] + 24.44)
    assert p["conservative_total"] > p["expected_total"]


def test_p3_projection_formula_still_holds():
    assert 0.903 * 81 + 10 == pytest.approx(83.14, abs=0.01)  # DEC-30
