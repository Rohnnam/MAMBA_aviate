"""P8.9 (DEC-62). train/run_p8c.py: the seven runs in order, the commands, what counts as complete, resume and stop."""
import json
import subprocess

import pytest

from audit import p8_suite as su
from audit.p8_model import fstar_spec
from train import run_p8c as rp
from train import train_p8c as tp
from utils.runlog import REPO_ROOT

SPEC = fstar_spec(REPO_ROOT)


def test_the_stage_is_the_seven_instances_in_order_on_fold_0_seed_0():
    runs = rp.stage_runs("suite")
    assert [r["instance"] for r in runs] == ["F5a", "F5b", "F5c", "F6", "F7a", "F7b", "F7c"] == list(su.ORDER)
    assert all(r["fold"] == 0 and r["seed"] == 0 for r in runs) and len(runs) == 7
    with pytest.raises(ValueError, match="not defined"):
        rp.stage_runs("controls")  # that stage belongs to train.run_p8


def test_run_ids_follow_the_pattern_of_the_controls_and_do_not_collide_with_them():
    ids = [rp.rid_of(SPEC, r) for r in rp.stage_runs("suite")]
    assert ids[0] == "A1x_d64_m1_f5a_lr1e-3_dev0_s0" and ids[3] == "A1x_d64_m1_f6_lr1e-3_dev0_s0" and len(set(ids)) == 7
    from train.train_p8 import run_id

    controls = {run_id(SPEC, v, f) for v in ("oponly", "mononly") for f in (0, 1)}
    assert not controls & set(ids) and "A1x_d64_m1_lr1e-3_dev0_s0" not in ids  # nor with the F* run
    assert tp.run_id_of(SPEC, "F7c", smoke=True) == "smoke_A1x_d64_m1_f7c_lr1e-3_dev0_s0"


def test_the_command_is_a_call_of_train_p8c():
    r = rp.stage_runs("suite")[3]
    cmd = rp.command(r, "/x/runs", python="PY", workers=2)
    assert cmd == ["PY", "-m", "train.train_p8c", "--instance", "F6", "--fold", "0", "--seed", "0", "--runs-root", "/x/runs", "--num-workers", "2"]
    assert "--num-workers" not in rp.command(r, "/x/runs", python="PY", workers=0)


def fake_run(root, rid, complete=True, auroc=0.8):
    d = root / rid
    d.mkdir(parents=True)
    (d / "config.yaml").write_text("x: 1\n")
    if complete:
        (d / "metrics.json").write_text(json.dumps({"val": {"auroc": auroc}, "epochs_run": 7, "train_gpu_hours": 1.5, "stop_reason": "early_stop"}))


def test_status_counts_complete_runs_only(tmp_path, capsys):
    runs = rp.stage_runs("suite")
    fake_run(tmp_path, rp.rid_of(SPEC, runs[0]))
    fake_run(tmp_path, rp.rid_of(SPEC, runs[1]), complete=False)
    assert rp.print_status(tmp_path, SPEC, runs) == 1
    out = capsys.readouterr().out
    assert "f5a" in out and "AUROC 0.8000" in out and "partial" in out and "todo" in out and "1 of 7 complete." in out


def test_dry_run_prints_only_the_runs_that_are_not_complete(tmp_path, capsys):
    runs = rp.stage_runs("suite")
    fake_run(tmp_path, rp.rid_of(SPEC, runs[0]))
    assert rp.main(["--stage", "suite", "--runs-root", str(tmp_path), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "--instance F5a" not in out and out.count("train.train_p8c") == 6 and "--instance F7c" in out and "complete. Skipped." in out


def test_the_launcher_stops_at_the_first_failure_and_deletes_nothing(tmp_path, monkeypatch, capsys):
    calls = []

    def fake(cmd, **kw):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 1 if "F5b" in cmd else 0)

    monkeypatch.setattr(rp.subprocess, "run", fake)
    assert rp.main(["--stage", "suite", "--runs-root", str(tmp_path), "--num-workers", "0"]) == 1
    assert [c[c.index("--instance") + 1] for c in calls] == ["F5a", "F5b"]
    assert "FAILED with code 1" in capsys.readouterr().out and (tmp_path / "_logs").is_dir()


def test_a_second_call_goes_on_where_the_first_stopped(tmp_path, monkeypatch):
    runs = rp.stage_runs("suite")
    order = []

    def fake(cmd, **kw):
        name = cmd[cmd.index("--instance") + 1]
        order.append(name)
        fake_run(tmp_path, tp.run_id_of(SPEC, name))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(rp.subprocess, "run", fake)
    fake_run(tmp_path, rp.rid_of(SPEC, runs[0]))
    fake_run(tmp_path, rp.rid_of(SPEC, runs[1]))
    assert rp.main(["--stage", "suite", "--runs-root", str(tmp_path)]) == 0
    assert order == ["F5c", "F6", "F7a", "F7b", "F7c"]
    assert rp.print_status(tmp_path, SPEC, runs) == 7
