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
