"""P5 checks G5.1 to G5.4 (train/p5_checks.py). Fake run folders are made from the saved selection files of the repo; the real runs are checked on the laptop."""
import json
from pathlib import Path

import pytest
import torch
import yaml

from models import fleetstate as fs
from tests.p5n_synth import make_world
from tests.test_p3_models import SIZES, make_inputs
from tests.test_p4a_fleetstate import randomize
from train import p5_checks as pc
from train import run_p5n as rp

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "docs" / "results"


def write_metrics(runs, rid, auroc, n_params=1000, hours=1.0, epochs=10, best=5, stop="early_stop"):
    d = Path(runs) / rid
    d.mkdir(parents=True, exist_ok=True)
    (d / "metrics.json").write_text(json.dumps({"val": {"auroc": auroc}, "n_params": n_params, "best_epoch": best, "epochs_run": epochs, "stop_reason": stop, "train_gpu_hours": hours}))


def fake_runs(runs):
    """All NGAFID runs of the plan, with the AUROC values that the saved selection files hold; A0 runs; the six N-CMAPSS runs."""
    from train.run_p5 import KIND, SEED, run_id
    from models.grid import grid_name, parse_name
    from train.run_p5 import selected_run

    for st in ("1", "2", "3"):
        for r in json.loads((RES / f"P5_stage{st}_selection.json").read_text())["rows"]:
            write_metrics(runs, r["id"], r["auroc"], r["n_params"], r["hours"], r["epochs_run"], r["best_epoch"], r["stop_reason"])
    s4 = json.loads((RES / "P5_stage4_ruleI.json").read_text())
    for r in s4["rows"]:
        write_metrics(runs, r["id"], r["auroc"], r["n_params"], r["hours"], r["epochs_run"], r["best_epoch"], r["stop_reason"])
    model, lr = selected_run(3)
    _, d, w, ssm = parse_name(model)
    write_metrics(runs, run_id(grid_name("A2x", d, w, ssm), lr, KIND, 0, SEED), s4["auroc_other"]["A2"]["0"])
    for rid in pc.planned_runs()["ngafid_p5"] + pc.planned_runs()["a0_dev"]:  # stage 5 and 6 runs, A0 runs: any value
        if not (Path(runs) / rid / "metrics.json").exists():
            write_metrics(runs, rid, 0.8)
    for r in rp.run_list():
        d_ = Path(runs) / rp.run_id(r["kind"], r["seed"])
        d_.mkdir(parents=True, exist_ok=True)
        (d_ / "metrics.json").write_text("{}")
        (d_ / "eval_metrics.json").write_text("{}")
        (d_ / "config.yaml").write_text(yaml.safe_dump({"g5_4": {"channels": ["a"], "n_w": 4, "n_x_s": 14, "theta_or_xv_channels": []}}))


# ---------------------------------------------------------------------------------------------- G5.1
def test_the_planned_runs_are_17_plus_4_plus_6():
    p = pc.planned_runs()
    assert {k: len(v) for k, v in p.items()} == pc.EXPECTED
    ng = p["ngafid_p5"]
    assert len(set(ng)) == 17
    for rid in ("A3x_d64_w512_m1_lr1e-3_dev0_s0", "A3x_d64_w512_m2_lr1e-3_dev0_s0", "A2x_d64_w512_m1_lr1e-3_dev0_s0", "A1x_d64_m1_lr1e-3_dev1_s0", "A1px_d64_m1_lr1e-3_dev1_s0",
                "A1x_d64_m1_lr1e-3_dev2_s0", "A1x_d64_m1_lr1e-3_dev3_s0", "A1x_d64_m1_lr1e-3_dev0_s1", "A1x_d64_m1_lr1e-3_dev0_s2"):
        assert rid in ng
    assert "A2x_d64_w512_m1_lr1e-3_dev1_s0" not in ng  # the A2 run on fold 1 was stopped and is not planned (DEC-45)
    assert p["ncmapss"] == ["FstarN_ds02_s0", "A0N_ds02_s0", "FstarN_ds02_s1", "A0N_ds02_s1", "FstarN_ds02_s2", "A0N_ds02_s2"]


def test_g51_passes_when_everything_is_complete_and_names_what_is_missing(tmp_path):
    runs = tmp_path / "runs"
    fake_runs(runs)
    r = pc.check_g51(runs)
    assert r["pass"] and r["n_complete"] == r["n_planned"] == 27 and r["missing"] == []
    (runs / "A1x_d64_m1_lr1e-3_dev3_s0" / "metrics.json").unlink()
    (runs / "A0N_ds02_s2" / "eval_metrics.json").unlink()
    r = pc.check_g51(runs)
    assert not r["pass"] and r["n_complete"] == 25
    assert "A1x_d64_m1_lr1e-3_dev3_s0 (todo)" in r["missing"] or any(m.startswith("A1x_d64_m1_lr1e-3_dev3_s0") for m in r["missing"])
    assert any(m.startswith("A0N_ds02_s2") for m in r["missing"])


# ---------------------------------------------------------------------------------------------- G5.2
DEC_TEXT = """## DEC-39
Phase/task: x
Result: selected AAA_s0. highest VAL AUROC, difference to the second 0.0150 >= 0.005.
Notes: (1) none.

## DEC-46
Rule: y
Result: SWA: mean gain -0.0019, higher in 0 of 2 folds -> REMOVE (decided from fold 0). Phase-delta: mean gain +0.0100 (fold 0 +0.0061), higher in 2 of 2 folds -> KEEP. F* = A1px_d64_m1 (two stacks).
Consequences: (a) x.
"""


def test_parsing_of_the_decision_records():
    assert pc.decision_selected(pc.decision_section(DEC_TEXT, "DEC-39")) == "AAA_s0"
    r = pc.decision_rule_i(pc.decision_section(DEC_TEXT, "DEC-46"))
    assert r == {"swa": {"keep": False, "mean_gain": -0.0019}, "phase_delta": {"keep": True, "mean_gain": 0.01}, "fstar_model": "A1px_d64_m1"}
    with pytest.raises(KeyError):
        pc.decision_section(DEC_TEXT, "DEC-99")


def test_the_real_records_parse_to_the_known_results():
    text = (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8")
    assert pc.decision_selected(pc.decision_section(text, "DEC-39")) == "A3x_d64_w128_m1_lr1e-3_dev0_s0"
    assert pc.decision_selected(pc.decision_section(text, "DEC-40")) == "A3x_d64_w512_m1_lr1e-3_dev0_s0"
    assert pc.decision_selected(pc.decision_section(text, "DEC-42")) == "A3x_d64_w512_m1_lr1e-3_dev0_s0"
    r = pc.decision_rule_i(pc.decision_section(text, "DEC-46"))
    assert r["swa"]["keep"] is False and r["phase_delta"]["keep"] is False and r["fstar_model"] == "A1x_d64_m1" and r["phase_delta"]["mean_gain"] == -0.0019


def test_g52_passes_on_the_saved_results(tmp_path):
    runs = tmp_path / "runs"
    fake_runs(runs)
    r = pc.check_g52(runs)
    assert r["pass"], r["problems"]
    assert set(r["stages"]) == {"1", "2", "3", "4"} and r["stages"]["1"]["selected_in_record"] == "A3x_d64_w128_m1_lr1e-3_dev0_s0"
    assert r["stages"]["4"]["fstar_now"] == "A1x_d64_m1" == r["fstar_yaml_model"] and r["fstar_yaml_equals_rule_i"]


def test_g52_fails_when_a_run_metric_differs_from_the_record(tmp_path):
    runs = tmp_path / "runs"
    fake_runs(runs)
    write_metrics(runs, "A3x_d64_w128_m1_lr1e-3_dev0_s0", 0.70, n_params=246996)  # the winner of stage 1 gets a worse AUROC: the selection changes
    r = pc.check_g52(runs)
    assert not r["pass"] and any("stage 1" in p for p in r["problems"]) and r["stages"]["1"]["selected_now"] != r["stages"]["1"]["selected_in_record"]


# ---------------------------------------------------------------------------------------------- G5.3
def fstar_like(seed=0):
    torch.manual_seed(seed)
    return randomize(fs.FleetState(SIZES, d_model=32, backend="ref").eval())


def flights(lengths=(14, 9)):
    import numpy as np

    out = []
    for s, t in enumerate(lengths):
        out.append((make_inputs([t], seed=s), np.zeros((t, 3))))
    return out


def test_g53_with_trained_weights(tmp_path):
    trained = fstar_like(1)
    d = tmp_path / "runs" / "RUN"
    d.mkdir(parents=True)
    torch.save(trained.state_dict(), d / "best.pt")
    res = pc.g53_from_checkpoint(lambda: fstar_like(0), d / "best.pt", flights(), 1e-3)
    assert res["pass"] and res["n_flights"] == 2 and res["weights"]["run"] == "RUN" and len(res["weights"]["sha256"]) == 64 and res["weights"]["phase_delta"] is False
    assert res["max_rel_err"]["R"] < 1e-3
    assert not pc.g53_from_checkpoint(lambda: fstar_like(0), d / "best.pt", flights(), 0.0)["pass"]  # a tolerance of 0 cannot be met in float arithmetic


def test_g53_uses_the_trained_weights_not_the_built_ones(tmp_path):
    from models.streaming import model_hash

    d = tmp_path / "RUN"
    d.mkdir()
    a, b = fstar_like(1), fstar_like(2)
    assert model_hash(a) != model_hash(b)
    torch.save(a.state_dict(), d / "best.pt")
    pc.g53_from_checkpoint(lambda: b, d / "best.pt", flights((8,)), 1e-3)  # build() returns b; the checkpoint of a is loaded into it
    assert model_hash(b) == model_hash(a)


def test_g53_needs_the_checkpoint(tmp_path):
    with pytest.raises(FileNotFoundError):
        pc.g53_from_checkpoint(lambda: fstar_like(), tmp_path / "nope.pt", flights(), 1e-3)


# ---------------------------------------------------------------------------------------------- G5.4
def test_g54_live_on_a_synthetic_model_file(tmp_path):
    store, sp = make_world(tmp_path / "w")
    r = pc.check_g54_live(store, sp)
    assert r["pass"] and r["theta_or_xv_channels"] == [] and r["widths"]["x_operational"] == 4 and r["widths"]["x_monitoring"] == 14 and r["keys_equal_allowed_list"]


def test_g54_runs_need_the_saved_check(tmp_path):
    runs = tmp_path / "runs"
    fake_runs(runs)
    ok, rows = pc.check_g54_runs(runs)
    assert ok and len(rows) == 6
    (runs / "FstarN_ds02_s1" / "config.yaml").write_text(yaml.safe_dump({"g5_4": {"n_w": 4, "n_x_s": 14, "theta_or_xv_channels": ["T40"]}}))
    ok, rows = pc.check_g54_runs(runs)
    assert not ok and rows["FstarN_ds02_s1"]["saved_check"] is False
    (runs / "A0N_ds02_s0" / "config.yaml").unlink()
    ok, rows = pc.check_g54_runs(runs)
    assert rows["A0N_ds02_s0"]["saved_check"] is False


def test_g54_fails_when_the_model_file_has_a_theta_channel(tmp_path):
    store, sp = make_world(tmp_path / "w", xs_names=["T24", "T30", "T48", "T50", "P15", "P2", "P21", "P24", "Ps30", "P40", "P50", "Nf", "Nc", "fan_eff_mod"])
    with pytest.raises(AssertionError):
        pc.check_g54_live(store, sp)


# ---------------------------------------------------------------------------------------------- main
def test_main_writes_the_json_and_the_exit_code(tmp_path, capsys):
    runs = tmp_path / "runs"
    fake_runs(runs)
    out = tmp_path / "P5_checks.json"
    assert pc.main(["--runs-root", str(runs), "--out", str(out), "--only", "g51,g52"]) == 0
    res = json.loads(out.read_text())
    assert res["pass"] and set(res["checks"]) == {"G5.1", "G5.2"} and res["records"]["R5.3"].startswith("not produced")
    (runs / "A1x_d64_m1_lr1e-3_dev2_s0" / "metrics.json").unlink()
    assert pc.main(["--runs-root", str(runs), "--out", str(out), "--only", "g51"]) == 3
    assert "G5.1: FAIL" in capsys.readouterr().out and not json.loads(out.read_text())["pass"]


def test_a_check_that_cannot_run_is_a_fail_with_the_reason(tmp_path, capsys):
    out = tmp_path / "o.json"
    assert pc.main(["--runs-root", str(tmp_path / "nothing"), "--out", str(out), "--only", "g52"]) == 3
    c = json.loads(out.read_text())["checks"]["G5.2"]
    assert c["pass"] is False and "error" in c
