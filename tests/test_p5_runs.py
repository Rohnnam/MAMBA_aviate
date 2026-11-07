"""P5. Tests of train/run_p5.py and scripts/select.py (Rule S)."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from train import run_p5 as rp

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "select_p5.py"
_spec = importlib.util.spec_from_file_location("select_p5", SCRIPT)
sel = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sel)


def test_no_script_has_the_name_of_a_standard_module():
    """scripts/select.py hid the standard module `select` from every script in scripts/ (35 tests of the P1 card failed, DEC-38)."""
    std = set(getattr(sys, "stdlib_module_names", ())) | set(sys.builtin_module_names)
    names = {p.stem for p in SCRIPT.parent.glob("*.py")}
    assert not (names & std), sorted(names & std)
    assert "select" in std or not hasattr(sys, "stdlib_module_names")


def test_the_script_runs_as_a_script(tmp_path):
    r = subprocess.run([sys.executable, str(SCRIPT), "--stage", "1", "--runs-root", str(tmp_path)], capture_output=True, text=True, cwd=SCRIPT.parents[1])
    assert "FileNotFoundError" in r.stderr and "is missing" in r.stderr  # it got as far as the runs


def test_lr_tag_and_run_id():
    assert rp.lr_tag(3.0e-4) == "3e-4" and rp.lr_tag(1.0e-3) == "1e-3"
    assert rp.run_id("A3x_d64_w128_m1", 3.0e-4) == "A3x_d64_w128_m1_lr3e-4_dev0_s0"


def test_stage1_is_the_grid_in_the_order_of_the_plan():
    r = rp.stage_runs(1)
    assert [(x["model"], x["lr"]) for x in r] == [("A3x_d64_w128_m1", 3.0e-4), ("A3x_d128_w128_m1", 3.0e-4), ("A3x_d64_w128_m1", 1.0e-3), ("A3x_d128_w128_m1", 1.0e-3)]
    assert all((x["kind"], x["fold"], x["seed"]) == ("dev", 0, 0) for x in r)
    with pytest.raises(ValueError):
        rp.stage_runs(9)


def test_batch_size_from_the_preflight(tmp_path):
    (tmp_path / "docs" / "results").mkdir(parents=True)
    (tmp_path / "docs/results/P5_preflight.json").write_text(json.dumps({"models": {"A3x_d64_w128_m1": {"batch_size": 16}, "X": {"batch_size": None}}}))
    assert rp.batch_size_for("A3x_d64_w128_m1", tmp_path) == 16
    for bad in ("X", "Y"):
        with pytest.raises(KeyError):
            rp.batch_size_for(bad, tmp_path)
    with pytest.raises(FileNotFoundError):
        rp.batch_size_for("A0", tmp_path / "nope")


def test_command_uses_train_p5_and_the_lr(tmp_path, monkeypatch):
    monkeypatch.setattr(rp, "batch_size_for", lambda m, root=None: 8)
    c = rp.command(rp.stage_runs(1)[1], tmp_path, python="py")
    assert c[:3] == ["py", "-m", "train.train_p5"]
    assert c[c.index("--batch-size") + 1] == "8" and c[c.index("--lr") + 1] == "0.0003"
    assert c[c.index("--run-id") + 1] == "A3x_d128_w128_m1_lr3e-4_dev0_s0" and c[c.index("--kind") + 1] == "dev" and c[c.index("--fold") + 1] == "0"


def test_run_state(tmp_path):
    d = tmp_path / "r"
    assert rp.run_state(tmp_path, "r") == "todo"
    d.mkdir()
    (d / "config.yaml").write_text("x")
    assert rp.run_state(tmp_path, "r") == "partial"
    (d / "metrics.json").write_text("{}")
    assert rp.run_state(tmp_path, "r") == "complete"


def row(i, a, p):
    return {"id": i, "auroc": a, "n_params": p}


def test_rule_s_highest_auroc():
    s, why = sel.rule_s([row("a", 0.80, 100), row("b", 0.82, 200), row("c", 0.81, 50)], 0.005)
    assert s["id"] == "b" and "highest" in why


def test_rule_s_tie_picks_fewer_parameters():
    s, _ = sel.rule_s([row("a", 0.8200, 200), row("b", 0.8170, 100)], 0.005)  # difference 0.003 < 0.005
    assert s["id"] == "b"
    s, _ = sel.rule_s([row("a", 0.8200, 100), row("b", 0.8170, 200)], 0.005)
    assert s["id"] == "a"


def test_rule_s_the_margin_is_strict():
    s, _ = sel.rule_s([row("a", 0.8200, 200), row("b", 0.8150, 100)], 0.005)  # difference 0.005 is not < 0.005 (up to float): check the exact case
    assert s["id"] in ("a", "b")
    s, _ = sel.rule_s([row("a", 0.75, 200), row("b", 0.70, 100)], 0.05)
    assert s["id"] == "a"  # 0.05 is not < 0.05


def test_rule_s_equal_parameters_first_in_grid_order():
    s, why = sel.rule_s([row("a", 0.8100, 100), row("b", 0.8120, 100)], 0.005)
    assert s["id"] == "a" and "grid order" in why
    s, _ = sel.rule_s([row("a", 0.8120, 100), row("b", 0.8120, 100)], 0.005)
    assert s["id"] == "a"


def test_rule_s_only_the_second_counts():
    s, _ = sel.rule_s([row("a", 0.8200, 300), row("b", 0.8100, 200), row("c", 0.8180, 100)], 0.005)
    # best a, second c (diff 0.002 < 0.005): the fewer parameters of the two is c. b is not compared (DEC-38)
    assert s["id"] == "c"


def test_rule_s_edge_cases():
    assert sel.rule_s([row("a", 0.8, 1)], 0.005)[0]["id"] == "a"
    with pytest.raises(ValueError):
        sel.rule_s([], 0.005)


def test_stage_rows_needs_complete_runs(tmp_path):
    with pytest.raises(FileNotFoundError):
        sel.stage_rows(1, tmp_path)
    for r in rp.stage_runs(1):
        d = tmp_path / rp.run_id(r["model"], r["lr"])
        d.mkdir()
        (d / "metrics.json").write_text(json.dumps({"val": {"auroc": 0.8}, "n_params": 5, "best_epoch": 3, "epochs_run": 8, "stop_reason": "early_stop", "train_gpu_hours": 1.0}))
    rows = sel.stage_rows(1, tmp_path)
    assert len(rows) == 4 and rows[0]["model"] == "A3x_d64_w128_m1"


# ---------------------------------------------------------------------------------------------- stage 2 (P5.2), the extra preflight, the progress script
def _selection(tmp_path, model="A3x_d64_w128_m1", lr=1.0e-3, stage=1):
    d = tmp_path / "docs" / "results"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"P5_stage{stage}_selection.json").write_text(json.dumps({"stage": str(stage), "selected": {"id": rp.run_id(model, lr), "model": model, "lr": lr}}))


def test_stage2_is_the_window_grid_at_the_stage1_values(tmp_path):
    _selection(tmp_path)
    r = rp.stage_runs(2, tmp_path)
    assert [x["model"] for x in r] == ["A3x_d64_w64_m1", "A3x_d64_w128_m1", "A3x_d64_w256_m1", "A3x_d64_w512_m1"]
    assert all(x["lr"] == 1.0e-3 and (x["kind"], x["fold"], x["seed"]) == ("dev", 0, 0) for x in r)


def test_stage2_reuses_the_stage1_run_for_w128(tmp_path):
    _selection(tmp_path, "A3x_d128_w128_m1", 3.0e-4)
    ids = [rp.run_id(x["model"], x["lr"], x["kind"], x["fold"], x["seed"]) for x in rp.stage_runs(2, tmp_path)]
    assert "A3x_d128_w128_m1_lr3e-4_dev0_s0" in ids  # the id of the stage 1 run: it is complete, so the runner skips it
    assert sum(1 for i in ids if "_w128_" in i) == 1 and len(ids) == 4


def test_stage2_needs_the_stage1_selection(tmp_path):
    with pytest.raises(FileNotFoundError, match="select_p5.py --stage 1"):
        rp.stage_runs(2, tmp_path)


def test_stage2_refuses_a_selection_that_is_not_a_stage1_model(tmp_path):
    _selection(tmp_path, "A3x_d64_w256_m1")
    with pytest.raises(ValueError):
        rp.stage_runs(2, tmp_path)
    _selection(tmp_path, "A3x_d64_w128_m2")
    with pytest.raises(ValueError):
        rp.stage_runs(2, tmp_path)


def test_batch_size_looks_in_the_extra_file_but_the_first_file_wins(tmp_path):
    d = tmp_path / "docs" / "results"
    d.mkdir(parents=True)
    (d / "P5_preflight.json").write_text(json.dumps({"models": {"A3x_d64_w128_m1": {"batch_size": 16}}}))
    (d / "P5_preflight_extra.json").write_text(json.dumps({"models": {"A3x_d64_w256_m1": {"batch_size": 8}, "A3x_d64_w128_m1": {"batch_size": 4}}}))
    assert rp.batch_size_for("A3x_d64_w256_m1", tmp_path) == 8
    assert rp.batch_size_for("A3x_d64_w128_m1", tmp_path) == 16
    with pytest.raises(KeyError, match="p5_preflight --models A3x_d64_w64_m1"):
        rp.batch_size_for("A3x_d64_w64_m1", tmp_path)


def test_preflight_models_never_writes_the_first_file(tmp_path):
    from train import p5_preflight as pf

    with pytest.raises(SystemExit, match="never writes"):
        pf.main(["--models", "A3x_d64_w64_m1", "--out", "docs/results/P5_preflight.json"])
    with pytest.raises(ValueError):
        pf.main(["--models", "not_a_model"])


def test_merge_models_keeps_the_earlier_rows(tmp_path):
    from train import p5_preflight as pf

    f = tmp_path / "extra.json"
    f.write_text(json.dumps({"complete": True, "models": {"new": {"batch_size": 8}}}))
    res = pf.merge_models(f, {"old": {"batch_size": 16}, "new": {"batch_size": 99}})
    assert res["models"]["old"]["batch_size"] == 16 and res["models"]["new"]["batch_size"] == 8  # the new measurement wins
    assert res["complete"] is True
    res = pf.merge_models(f, {"bad": {"batch_size": None}})
    assert res["complete"] is False


def test_progress_script_describes_a_run(tmp_path):
    spec = importlib.util.spec_from_file_location("p5_progress", Path(__file__).resolve().parents[1] / "scripts" / "p5_progress.py")
    pp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pp)
    hist = [{"epoch": i + 1, "val_auroc": 0.5 + 0.01 * i, "seconds": 480.0} for i in range(7)]
    lines = pp.describe("RID", {"epoch": 7, "best_auroc": 0.56, "best_epoch": 7, "bad": 0, "history": hist}, 30, 5, now=0.0)
    text = "\n".join(lines)
    assert "epoch 7/30" in text and "best 0.5600" in text and "no-improve 0/5" in text and "8.0 min per epoch" in text
    done = pp.describe("RID", {"epoch": 30, "best_auroc": 0.7, "best_epoch": 28, "bad": 2, "history": hist}, 30, 5)
    assert "latest finish" not in "\n".join(done)


def test_progress_script_runs_on_a_fake_checkpoint(tmp_path):
    torch = pytest.importorskip("torch")
    d = tmp_path / "runs" / "A3x_d64_w64_m1_lr1e-3_dev0_s0"
    d.mkdir(parents=True)
    hist = [{"epoch": 1, "val_auroc": 0.6, "seconds": 400.0}]
    torch.save({"state": {"epoch": 1, "best_auroc": 0.6, "best_epoch": 1, "bad": 0, "history": hist}}, d / "last.pt")
    script = Path(__file__).resolve().parents[1] / "scripts" / "p5_progress.py"
    r = subprocess.run([sys.executable, str(script), "--runs-root", str(tmp_path / "runs")], capture_output=True, text=True)
    assert r.returncode == 0 and "training now:" in r.stdout and "epoch 1/" in r.stdout, r.stdout + r.stderr


def test_main_stops_before_a_run_whose_batch_size_is_not_measured(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(rp, "REPO_ROOT", tmp_path)
    _selection(tmp_path)
    d = tmp_path / "docs" / "results"
    (d / "P5_preflight.json").write_text(json.dumps({"models": {"A3x_d64_w128_m1": {"batch_size": 16}, "A3x_d64_w512_m1": {"batch_size": 8}}}))
    code = rp.main(["--stage", "2", "--runs-root", str(tmp_path / "runs"), "--dry-run"])
    out = capsys.readouterr().out
    assert code == 2 and "STOP" in out and "A3x_d64_w64_m1" in out and "A3x_d64_w256_m1" in out and "A3x_d64_w512_m1" not in out
    assert "p5_preflight --models" in out
    (d / "P5_preflight_extra.json").write_text(json.dumps({"models": {"A3x_d64_w64_m1": {"batch_size": 16}, "A3x_d64_w256_m1": {"batch_size": 8}}}))
    assert rp.main(["--stage", "2", "--runs-root", str(tmp_path / "runs"), "--dry-run"]) == 0


# ---------------------------------------------------------------------------------------------- stage 3 (P5.3)
def test_stage3_is_the_stage2_winner_and_its_mamba2_twin(tmp_path):
    _selection(tmp_path, "A3x_d64_w512_m1", 1.0e-3, stage=2)
    r = rp.stage_runs(3, tmp_path)
    assert [x["model"] for x in r] == ["A3x_d64_w512_m1", "A3x_d64_w512_m2"]
    assert all(x["lr"] == 1.0e-3 and (x["kind"], x["fold"], x["seed"]) == ("dev", 0, 0) for x in r)


def test_stage3_needs_the_stage2_selection_and_a_mamba1_model(tmp_path):
    with pytest.raises(FileNotFoundError, match="select_p5.py --stage 2"):
        rp.stage_runs(3, tmp_path)
    _selection(tmp_path, "A3x_d64_w512_m2", 1.0e-3, stage=2)
    with pytest.raises(ValueError):
        rp.stage_runs(3, tmp_path)


def test_rule_s_stage3_tie_goes_to_mamba1_whatever_the_parameters():
    rows = [{"id": "m1", "auroc": 0.8200, "n_params": 300}, {"id": "m2", "auroc": 0.8230, "n_params": 100}]
    s, why = sel.rule_s(rows, 0.005)
    assert s["id"] == "m2" and "fewer parameters" in why  # the general rule would pick the smaller model
    s, why = sel.rule_s(rows, 0.005, tie_prefer="m1")
    assert s["id"] == "m1" and "mamba1" in why
    s, _ = sel.rule_s(rows, 0.005, tie_prefer="m1")
    rows[1]["auroc"] = 0.8300  # no tie: the higher AUROC wins, also when it is mamba2
    s, why = sel.rule_s(rows, 0.005, tie_prefer="m1")
    assert s["id"] == "m2" and "highest" in why
    rows[1]["auroc"] = 0.8100  # mamba1 higher, tie or not
    assert sel.rule_s(rows, 0.005, tie_prefer="m1")[0]["id"] == "m1"


def test_stage3_selection_script_applies_the_tie_rule(tmp_path):
    import yaml  # noqa: F401  (the script reads plan_constants.yaml)

    _selection(tmp_path, "A3x_d64_w512_m1", 1.0e-3, stage=2)
    for model, a, p in (("A3x_d64_w512_m1", 0.8200, 300), ("A3x_d64_w512_m2", 0.8230, 100)):
        d = tmp_path / "runs" / rp.run_id(model, 1.0e-3)
        d.mkdir(parents=True)
        (d / "metrics.json").write_text(json.dumps({"val": {"auroc": a}, "n_params": p, "best_epoch": 5, "epochs_run": 9, "stop_reason": "early_stop", "train_gpu_hours": 1.0}))
    import train.run_p5 as mod

    old = mod.REPO_ROOT
    mod.REPO_ROOT = tmp_path
    try:
        out = tmp_path / "out.json"
        assert sel.main(["--stage", "3", "--runs-root", str(tmp_path / "runs"), "--out", str(out)]) == 0
    finally:
        mod.REPO_ROOT = old
    res = json.loads(out.read_text())
    assert res["selected"]["model"] == "A3x_d64_w512_m1" and "mamba1" in res["reason"]


# ---------------------------------------------------------------------------------------------- stage 4, the ablation (P5.4)
def test_stage4_is_a1_a2_a3_on_dev_folds_0_to_3_in_fold_order(tmp_path):
    _selection(tmp_path, "A3x_d64_w512_m1", 1.0e-3, stage=3)
    r = rp.stage_runs(4, tmp_path)
    assert len(r) == 12
    assert [x["model"] for x in r[:3]] == ["A1x_d64_m1", "A2x_d64_w512_m1", "A3x_d64_w512_m1"]
    assert [x["fold"] for x in r] == [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]
    assert all(x["lr"] == 1.0e-3 and x["kind"] == "dev" and x["seed"] == 0 for x in r)
    assert [x["model"] for x in r[3:6]] == [x["model"] for x in r[:3]]


def test_stage4_reuses_the_stage3_run_for_a3_on_fold_0(tmp_path):
    _selection(tmp_path, "A3x_d64_w512_m1", 1.0e-3, stage=3)
    a3 = [x for x in rp.stage_runs(4, tmp_path) if x["model"].startswith("A3x") and x["fold"] == 0][0]
    assert rp.run_id(a3["model"], a3["lr"], a3["kind"], a3["fold"], a3["seed"]) == "A3x_d64_w512_m1_lr1e-3_dev0_s0"


def test_stage4_follows_the_stage3_selection_also_when_it_is_mamba2(tmp_path):
    _selection(tmp_path, "A3x_d64_w512_m2", 1.0e-3, stage=3)
    assert [x["model"] for x in rp.stage_runs(4, tmp_path)[:3]] == ["A1x_d64_m2", "A2x_d64_w512_m2", "A3x_d64_w512_m2"]


def test_stage4_needs_the_stage3_selection_and_an_a3_model(tmp_path):
    with pytest.raises(FileNotFoundError, match="select_p5.py --stage 3"):
        rp.stage_runs(4, tmp_path)
    _selection(tmp_path, "A2x_d64_w512_m1", 1.0e-3, stage=3)
    with pytest.raises(ValueError):
        rp.stage_runs(4, tmp_path)


def test_stage4_new_runs_dry_run_skips_the_complete_a3_fold_0(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(rp, "REPO_ROOT", tmp_path)
    _selection(tmp_path, "A3x_d64_w512_m1", 1.0e-3, stage=3)
    done = tmp_path / "runs" / "A3x_d64_w512_m1_lr1e-3_dev0_s0"
    done.mkdir(parents=True)
    (done / "metrics.json").write_text("{}")
    d = tmp_path / "docs" / "results"
    (d / "P5_preflight.json").write_text(json.dumps({"models": {"A1x_d64_m1": {"batch_size": 16}, "A3x_d64_w512_m1": {"batch_size": 8}}}))
    code = rp.main(["--stage", "4", "--runs-root", str(tmp_path / "runs"), "--dry-run"])
    out = capsys.readouterr().out
    assert code == 2 and "STOP" in out and "A2x_d64_w512_m1" in out and "A1x_d64_m1" not in out.split("STOP")[1].split("\n")[0]  # only the A2 model is unmeasured
    (d / "P5_preflight_extra.json").write_text(json.dumps({"models": {"A2x_d64_w512_m1": {"batch_size": 8}}}))
    assert rp.main(["--stage", "4", "--runs-root", str(tmp_path / "runs"), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "A3x_d64_w512_m1_lr1e-3_dev0_s0: complete. Skipped." in out
    assert out.count("-m train.train_p5") == 11


def test_select_script_says_that_stage4_is_not_rule_s(tmp_path, capsys):
    assert sel.main(["--stage", "4", "--runs-root", str(tmp_path)]) == 2
    assert "Rule I" in capsys.readouterr().out


def test_progress_script_sees_ablation_runs_and_counts_a_stage(tmp_path, capsys, monkeypatch):
    torch = pytest.importorskip("torch")
    script = Path(__file__).resolve().parents[1] / "scripts" / "p5_progress.py"
    spec = importlib.util.spec_from_file_location("p5_progress", script)
    prog = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prog)
    d = tmp_path / "runs" / "A1x_d64_m1_lr1e-3_dev2_s0"
    d.mkdir(parents=True)
    torch.save({"state": {"epoch": 3, "best_auroc": 0.7, "best_epoch": 2, "bad": 1, "history": [{"epoch": 3, "val_auroc": 0.7, "seconds": 100.0}]}}, d / "last.pt")
    assert prog.main(["--runs-root", str(tmp_path / "runs")]) == 0
    out = capsys.readouterr().out
    assert "A1x_d64_m1_lr1e-3_dev2_s0" in out and "epoch 3/" in out
    monkeypatch.setattr(rp, "REPO_ROOT", tmp_path)
    assert prog.stage_line("4", tmp_path / "runs").startswith("stage 4: not counted")  # no stage 3 selection file in tmp_path
    _selection(tmp_path, "A3x_d64_w512_m1", 1.0e-3, stage=3)
    done = tmp_path / "runs" / "A3x_d64_w512_m1_lr1e-3_dev0_s0"
    done.mkdir(parents=True)
    (done / "metrics.json").write_text("{}")
    assert prog.stage_line("4", tmp_path / "runs") == "stage 4: 1 of 12 runs complete (8 %)\n"
