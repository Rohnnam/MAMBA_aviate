"""P5.11 and P5.14. The launcher (train/run_p5n.py), its preflight, and Table E2 (scripts/make_e2.py) on synthetic data (CPU)."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest
import torch

from tests.p5n_synth import make_world
from train import run_p5n as rp

E2 = Path(__file__).resolve().parents[1] / "scripts" / "make_e2.py"
_spec = importlib.util.spec_from_file_location("make_e2", E2)
e2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(e2)


def write_preflight(root, fstar=16, a0=16):
    f = Path(root) / rp.PREFLIGHT
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"models": {"fstar": {"batch_size": fstar}, "a0": {"batch_size": a0}}}))


def test_run_ids_and_the_order_of_the_six_runs():
    assert rp.run_id("fstar", 0) == "FstarN_ds02_s0" and rp.run_id("a0", 2) == "A0N_ds02_s2"
    assert [(r["kind"], r["seed"]) for r in rp.run_list()] == [("fstar", 0), ("a0", 0), ("fstar", 1), ("a0", 1), ("fstar", 2), ("a0", 2)]
    assert rp.SEEDS == (0, 1, 2)


def test_state_of_a_run(tmp_path):
    d = tmp_path / "FstarN_ds02_s0"
    assert rp.run_state(tmp_path, d.name) == "todo"
    d.mkdir()
    (d / "config.yaml").write_text("x: 1")
    assert rp.run_state(tmp_path, d.name) == "partial"
    (d / "metrics.json").write_text("{}")
    assert rp.run_state(tmp_path, d.name) == "eval pending"
    (d / "eval_metrics.json").write_text("{}")
    assert rp.run_state(tmp_path, d.name) == "complete"


def test_batch_size_from_the_preflight(tmp_path):
    with pytest.raises(FileNotFoundError):
        rp.batch_size_for("fstar", tmp_path)
    write_preflight(tmp_path, 16, None)
    assert rp.batch_size_for("fstar", tmp_path) == 16
    with pytest.raises(KeyError):
        rp.batch_size_for("a0", tmp_path)


def test_command(tmp_path):
    write_preflight(tmp_path, 8, 4)
    c = rp.command({"kind": "a0", "seed": 2}, tmp_path / "runs", python="py", workers=2, repo_root=tmp_path)
    assert c[:4] == ["py", "-m", "train.train_ncmapss", "--model"] and c[c.index("--batch-size") + 1] == "4" and c[c.index("--seed") + 1] == "2"
    assert c[c.index("--run-id") + 1] == "A0N_ds02_s2" and c[-2:] == ["--num-workers", "2"]
    assert "--num-workers" not in rp.command({"kind": "a0", "seed": 2}, tmp_path / "runs", python="py", repo_root=tmp_path)


def test_the_launcher_dry_run_and_skip(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(rp, "REPO_ROOT", tmp_path)
    runs = tmp_path / "runs"
    assert rp.main(["--runs-root", str(runs), "--dry-run"]) == 2  # no preflight file
    assert "STOP" in capsys.readouterr().out
    write_preflight(tmp_path)
    done = runs / "FstarN_ds02_s0"
    done.mkdir(parents=True)
    (done / "metrics.json").write_text("{}")
    (done / "eval_metrics.json").write_text("{}")
    assert rp.main(["--runs-root", str(runs), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "FstarN_ds02_s0: complete. Skipped." in out and out.count("train.train_ncmapss") == 5


def test_status_lists_the_six_runs(tmp_path):
    lines = []
    assert rp.print_status(tmp_path, rp.run_list(), out=lines.append) == 0
    assert len(lines) == 7 and lines[-1] == "0 of 6 complete."


def test_preflight_writes_the_file_and_picks_a_batch_size(tmp_path):
    store, sp = make_world(tmp_path / "w")
    doc = rp.preflight(root=tmp_path, store=store, stats_path=sp, backend="ref", log=lambda *a: None)
    f = tmp_path / rp.PREFLIGHT
    assert json.loads(f.read_text()) == json.loads(json.dumps(doc))
    assert doc["models"]["fstar"]["batch_size"] == 16 and doc["models"]["a0"]["batch_size"] == 16
    assert doc["n_train"] == 38 and doc["n_val"] == 18 and doc["models"]["fstar"]["seconds_per_step"] > 0
    assert "EVAL" in doc["note"] and rp.batch_size_for("a0", tmp_path) == 16


def test_preflight_falls_back_to_a_smaller_batch_on_out_of_memory(tmp_path, monkeypatch):
    store, sp = make_world(tmp_path / "w")
    real = rp.measure
    tried = []

    def fake(kind, bs, *a, **k):
        tried.append((kind, bs))
        if bs > 8:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory (test)")
        return real(kind, bs, *a, **k)

    monkeypatch.setattr(rp, "measure", fake)
    doc = rp.preflight(root=tmp_path, store=store, stats_path=sp, backend="ref", log=lambda *a: None)
    assert tried == [("fstar", 16), ("fstar", 8), ("a0", 16), ("a0", 8)] and doc["models"]["fstar"]["batch_size"] == 8 and doc["models"]["a0"]["batch_size"] == 8


def test_preflight_with_no_batch_size_that_fits(tmp_path, monkeypatch):
    store, sp = make_world(tmp_path / "w")

    def fake(*a, **k):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory (test)")

    monkeypatch.setattr(rp, "measure", fake)
    doc = rp.preflight(root=tmp_path, store=store, stats_path=sp, backend="ref", log=lambda *a: None)
    assert doc["models"]["fstar"]["batch_size"] is None and doc["six_runs_hours_upper_bound_30_epochs"] is None
    with pytest.raises(KeyError):
        rp.batch_size_for("fstar", tmp_path)


def test_the_shell_script_starts_the_launcher():
    s = (Path(__file__).resolve().parents[1] / "scripts" / "run_p5n.sh").read_text()
    assert "train.run_p5n" in s and 'pgrep -f "train.run_p5"' in s and "systemd-inhibit" in s


def test_no_script_has_the_name_of_a_standard_module():
    std = set(getattr(sys, "stdlib_module_names", ())) | set(sys.builtin_module_names)
    assert not ({p.stem for p in E2.parent.glob("*.py")} & std)


# ---------------------------------------------------------------------------------------------- Table E2
def fake_runs(root, shift=0.0):
    for kind, base in (("fstar", 10.0), ("a0", 12.0)):
        for seed in rp.SEEDS:
            d = Path(root) / rp.run_id(kind, seed)
            d.mkdir(parents=True)
            r = base + shift + seed
            met = {"rmse": r, "mae": r * 0.8, "bias": 1.0, "nasa_score": r * 100, "nasa_score_mean": r * 0.5, "n": 202}
            (d / "metrics.json").write_text(json.dumps({"val": met, "epochs_run": 12 + seed, "best_epoch": 7, "n_params": 207105 if kind == "fstar" else 133313, "train_gpu_hours": 0.1}))
            by = {str(u): {"fc": fc, **met, "rmse": r + u / 100} for u, fc in ((11, 3), (14, 1), (15, 2))}
            (d / "eval_metrics.json").write_text(json.dumps({
                "eval": met, "mean_predictor": {"y_mean_train": 40.0, **{**met, "rmse": 30.0}}, "by_unit": by, "dev_fc": [3], "fc_seen_in_dev": {**met, "rmse": r - 1}, "fc_not_seen_in_dev": {**met, "rmse": r + 1},
            }))


def test_e2_table(tmp_path, capsys):
    fake_runs(tmp_path / "runs")
    assert e2.main(["--runs-root", str(tmp_path / "runs"), "--out-dir", str(tmp_path / "out")]) == 0
    md = (tmp_path / "out" / "E2.md").read_text()
    res = json.loads((tmp_path / "out" / "E2.json").read_text())
    assert "| F*-N | 11.000 ± 1.000" in md and "| A0-N | 13.000 ± 1.000" in md
    assert res["paired_f_minus_a0"]["eval_rmse"] == [-2.0, -2.0, -2.0] and "3 of 3 seeds have F*-N lower" in md
    assert "reference: predict the TRAIN mean of Y (40.0)" in md and res["mean_predictor"]["eval_rmse"] == 30.0
    assert "| 14 | 1 | no |" in md and "| 11 | 3 | yes |" in md and "Three seeds do not make a significance test" in md


def test_e2_stops_when_a_run_is_missing(tmp_path, capsys):
    fake_runs(tmp_path / "runs")
    (tmp_path / "runs" / "A0N_ds02_s2" / "eval_metrics.json").unlink()
    assert e2.main(["--runs-root", str(tmp_path / "runs"), "--out-dir", str(tmp_path / "out")]) == 2
    assert "A0N_ds02_s2" in capsys.readouterr().out and not (tmp_path / "out" / "E2.md").exists()
