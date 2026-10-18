"""Package 4: the registry autoload, the batch-size files, the G3.1 check, the launcher of the 16 runs, Table B1."""
import importlib
import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

import data.datasets as dd
import data.ngafid as ng
from models import registry
from tests.p3_synth import GROUP_SIZES, Dummy, SynthDS, make_store
from train import batch_sizes as bsz
from train import g31_overfit as g31
from train import run_table_p3a as rt

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------------------------- registry autoload
def test_autoload_registers_a_later_module(monkeypatch):
    mod = types.ModuleType("models.zz_later")
    mod.__dict__["_ran"] = True
    def load(name):
        registry.register("ZZ_LATER")(lambda sizes, backend: Dummy(sizes))
        return mod
    monkeypatch.setattr(registry, "_AUTOLOAD", ("models.zz_later",))
    monkeypatch.setattr(registry.importlib, "import_module", load)
    try:
        registry._autoload()
        assert "ZZ_LATER" in registry.model_names()
    finally:
        registry._BUILDERS.pop("ZZ_LATER", None)


def test_autoload_skips_a_missing_module(monkeypatch):
    monkeypatch.setattr(registry, "_AUTOLOAD", ("models.does_not_exist_p4",))
    registry._autoload()  # no error


def test_autoload_raises_an_error_inside_a_module(monkeypatch):
    def load(name):
        raise ModuleNotFoundError("No module named 'other_thing'", name="other_thing")
    monkeypatch.setattr(registry, "_AUTOLOAD", ("models.zz_broken",))
    monkeypatch.setattr(registry.importlib, "import_module", load)
    with pytest.raises(ModuleNotFoundError, match="other_thing"):
        registry._autoload()


def test_autoload_names_the_p4_module():
    assert registry._AUTOLOAD == ("models.fleetstate",)


# ---------------------------------------------------------------------------------------------- batch sizes
def write_bs(root, rel, chosen):
    p = Path(root) / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"chosen": chosen}))


def test_batch_size_for_reads_each_model(tmp_path):
    write_bs(tmp_path, bsz.FILES["A0"], 16)
    write_bs(tmp_path, bsz.FILES["InceptionTime"], 8)
    assert bsz.batch_size_for("A0", tmp_path) == 16
    assert bsz.batch_size_for("InceptionTime", tmp_path) == 8


@pytest.mark.parametrize("bad", [None, 0, -4, "8", 2.5])
def test_batch_size_for_stops_on_a_bad_value(tmp_path, bad):
    write_bs(tmp_path, bsz.FILES["A0"], bad)
    with pytest.raises(ValueError, match="no chosen batch size"):
        bsz.batch_size_for("A0", tmp_path)


def test_batch_size_for_stops_on_missing_file_or_model(tmp_path):
    with pytest.raises(FileNotFoundError):
        bsz.batch_size_for("A0", tmp_path)
    with pytest.raises(KeyError):
        bsz.batch_size_for("Other", tmp_path)


# ---------------------------------------------------------------------------------------------- G3.1
def test_pick_flights_is_fixed_sorted_and_the_right_size():
    ids = list(range(1000, 1300))[::-1]
    a = g31.pick_flights(ids)
    assert a == g31.pick_flights(sorted(ids)) and a == sorted(a) and len(a) == g31.N_FLIGHTS == 64 and set(a) <= set(ids)
    assert a != g31.pick_flights(ids, seed=1)


def test_g31_constants_are_the_plan_values():
    assert (g31.THRESHOLD, g31.N_FLIGHTS, g31.STEPS) == (0.95, 64, 300)


@pytest.fixture
def g31_world(monkeypatch, tmp_path):
    store = make_store()
    ds = SynthDS(n=80)
    registry.register("A0_G31")(lambda sizes, backend: Dummy(sizes))
    monkeypatch.setattr(ng, "NgafidStore", lambda *a, **k: store)
    monkeypatch.setattr(dd, "fold_datasets", lambda s, kind, k, **kw: (ds, SynthDS(n=8, seed=1)))
    monkeypatch.setattr(dd, "channel_groups", lambda s: {g: __import__("torch").arange(a, b) for g, (a, b) in {"operational": (0, 3), "monitoring": (3, 7), "mixed": (7, 9)}.items()})
    import train.checks as chk
    monkeypatch.setattr(chk, "check_fold", lambda *a, **k: {})
    monkeypatch.setattr(g31, "batch_size_for", lambda m: 16)
    monkeypatch.setattr(g31, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(g31, "RunLog", lambda rid, cfg, root="runs": __import__("utils.runlog", fromlist=["RunLog"]).RunLog(rid, cfg, root=tmp_path / "runs"))
    monkeypatch.setattr(registry, "build_model", lambda name, sizes, backend="auto": Dummy(GROUP_SIZES))
    yield tmp_path
    registry._BUILDERS.pop("A0_G31", None)


def test_g31_run_writes_a_result_and_a_run_directory(g31_world, monkeypatch):
    monkeypatch.setattr(g31, "STEPS", 20)
    r = g31.run(out="out/G3_1.json", device="cpu")
    saved = json.loads((g31_world / "out" / "G3_1.json").read_text())
    assert saved["check"] == "G3.1" and saved["n_flights"] == 64 and saved["steps"] == 20 and len(saved["flights"]) == 64
    assert saved["pass"] == (saved["train_accuracy"] >= 0.95) and r["train_accuracy"] == saved["train_accuracy"]
    assert (g31_world / "runs" / "G3_1_overfit_A0" / "metrics.json").exists()


def test_g31_pass_follows_the_threshold(g31_world, monkeypatch):
    monkeypatch.setattr(g31, "STEPS", 2)
    monkeypatch.setattr(g31, "THRESHOLD", 0.0)
    r = g31.run(out="out/G3_1.json", device="cpu")
    assert r["steps"] == 2 and r["pass"] is True


def test_g31_main_exit_code(g31_world, monkeypatch):
    monkeypatch.setattr(g31, "STEPS", 2)
    monkeypatch.setattr(g31, "THRESHOLD", 1.1)
    assert g31.main(["--out", "out/a.json", "--device", "cpu"]) == 3


def test_g31_overfit_learns_an_easy_task(tmp_path):
    from train import train_ngafid as tt
    from tests.p3_synth import make_groups
    ds = SynthDS(n=64)
    cfg = tt.config_from_constants(16, seed=0, lr=1e-2, max_steps=120, max_epochs=120)
    acc, res, n_pos = g31.overfit(Dummy(GROUP_SIZES), ds, make_groups(), cfg, tmp_path / "r", "cpu")
    assert res["steps"] == 120 and acc >= 0.95 and n_pos == 32


# ---------------------------------------------------------------------------------------------- launcher
def fake_complete(root, rid, auroc=0.8, hours=1.0):
    d = Path(root) / rid
    d.mkdir(parents=True, exist_ok=True)
    for f in ("config.yaml", "commit.txt", "env.txt"):
        (d / f).write_text("x")
    (d / "metrics.json").write_text(json.dumps({
        "val": {"auroc": auroc, "balanced_accuracy": 0.7, "f1": 0.6, "macro_f1": 0.5 if rid.startswith("A0") else None},
        "epochs_run": 7, "best_epoch": 3, "stop_reason": "early_stop", "train_gpu_hours": hours, "peak_gpu_mb": 1000.0}))


def test_table_has_16_runs_in_the_plan_order():
    t = rt.table_runs()
    assert len(t) == 16 and len(set(t)) == 16
    assert t[:4] == [("A0", "dev", f) for f in range(4)] and t[4:8] == [("A0", "random", f) for f in range(4)]
    assert t[8:12] == [("InceptionTime", "dev", f) for f in range(4)] and t[12:] == [("InceptionTime", "random", f) for f in range(4)]
    assert rt.run_id("A0", "dev", 2) == "A0_dev2_s0" and rt.SEED == 0


def test_run_state(tmp_path):
    assert rt.run_state(tmp_path, "A0_dev0_s0") == "todo"
    (tmp_path / "A0_dev0_s0").mkdir()
    (tmp_path / "A0_dev0_s0" / "config.yaml").write_text("x")
    assert rt.run_state(tmp_path, "A0_dev0_s0") == "partial"
    (tmp_path / "A0_dev0_s0" / "metrics.json").write_text("{}")
    assert rt.run_state(tmp_path, "A0_dev0_s0") == "complete"


def test_command_uses_the_model_batch_size(tmp_path, monkeypatch):
    monkeypatch.setattr(rt, "batch_size_for", lambda m: {"A0": 16, "InceptionTime": 8}[m])
    a = rt.command("A0", "dev", 1, tmp_path, python="PY")
    b = rt.command("InceptionTime", "random", 3, tmp_path, python="PY")
    assert a[:3] == ["PY", "-m", "train.train_ngafid"] and a[a.index("--batch-size") + 1] == "16" and a[a.index("--run-id") + 1] == "A0_dev1_s0"
    assert b[b.index("--batch-size") + 1] == "8" and b[b.index("--kind") + 1] == "random" and b[b.index("--fold") + 1] == "3"
    assert a[a.index("--seed") + 1] == "0" and a[a.index("--runs-root") + 1] == str(tmp_path)


@pytest.fixture
def launcher(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(rt, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(rt, "batch_size_for", lambda m: 16)
    return calls


def fake_run_factory(calls, fail_on=None, root=None):
    def run(cmd, cwd=None, stdout=None, stderr=None):
        rid = cmd[cmd.index("--run-id") + 1]
        calls.append(rid)
        if rid == fail_on:
            return types.SimpleNamespace(returncode=1)
        fake_complete(root, rid)
        return types.SimpleNamespace(returncode=0)
    return run


def test_launcher_runs_all_in_order_and_skips_complete(launcher, monkeypatch, tmp_path):
    root = tmp_path / "runs"
    fake_complete(root, "A0_dev0_s0")
    monkeypatch.setattr(rt.subprocess, "run", fake_run_factory(launcher, root=root))
    assert rt.main(["--runs-root", str(root)]) == 0
    assert launcher == [rt.run_id(*t) for t in rt.table_runs()][1:]
    assert (root / "_logs" / "A0_dev1_s0.log").exists()


def test_launcher_stops_at_the_first_failure(launcher, monkeypatch, tmp_path):
    root = tmp_path / "runs"
    monkeypatch.setattr(rt.subprocess, "run", fake_run_factory(launcher, fail_on="A0_dev2_s0", root=root))
    assert rt.main(["--runs-root", str(root)]) == 1
    assert launcher == ["A0_dev0_s0", "A0_dev1_s0", "A0_dev2_s0"]
    assert not (root / "A0_dev2_s0" / "metrics.json").exists()


def test_launcher_dry_run_and_status_start_nothing(launcher, monkeypatch, tmp_path, capsys):
    root = tmp_path / "runs"
    monkeypatch.setattr(rt.subprocess, "run", lambda *a, **k: pytest.fail("a run was started"))
    assert rt.main(["--runs-root", str(root), "--dry-run"]) == 0
    assert capsys.readouterr().out.count("train.train_ngafid") == 16
    fake_complete(root, "A0_dev0_s0")
    assert rt.main(["--runs-root", str(root), "--status"]) == 0
    out = capsys.readouterr().out
    assert "1 of 16 complete" in out and "A0_dev0_s0" in out


def test_launcher_script_is_valid_bash():
    import subprocess
    p = ROOT / "scripts" / "run_p3a.sh"
    assert subprocess.run(["bash", "-n", str(p)]).returncode == 0
    t = p.read_text()
    assert "train.run_table_p3a" in t and "nohup" in t and "systemd-inhibit" in t


# ---------------------------------------------------------------------------------------------- Table B1
@pytest.fixture(scope="module")
def b1():
    spec = importlib.util.spec_from_file_location("make_b1", ROOT / "scripts" / "make_b1.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def fill(root, dev=0.80, rnd=0.90, hours=2.0):
    for m, k, f in rt.table_runs():
        a = (dev if k == "dev" else rnd) + 0.01 * f - 0.015 * (m == "InceptionTime")
        fake_complete(root, rt.run_id(m, k, f), auroc=a, hours=hours)


def test_b1_numbers(b1, tmp_path):
    fill(tmp_path)
    runs, problems = b1.load_runs(tmp_path)
    assert not problems and len(runs) == 16
    s = b1.summary(runs)
    assert s["auroc_mean"][("A0", "dev")] == pytest.approx(0.815) and s["auroc_mean"][("A0", "random")] == pytest.approx(0.915)
    assert s["gap"]["A0"] == pytest.approx(0.10) and s["gap"]["InceptionTime"] == pytest.approx(0.10)
    assert s["mean_hours"] == pytest.approx(2.0) and s["projection"] == pytest.approx(2.0 * 81 + 10)
    assert s["over_budget"] is True  # 172 > 150
    mean, sd = b1.mean_sd([0.80, 0.81, 0.82, 0.83])
    assert mean == pytest.approx(0.815) and sd == pytest.approx(0.0129099, rel=1e-4)  # sample sd (ddof 1)


def test_b1_budget_edge(b1, tmp_path):
    fill(tmp_path, hours=(150 - 10) / 81)
    s = b1.summary(b1.load_runs(tmp_path)[0])
    assert s["projection"] == pytest.approx(150.0) and s["over_budget"] is False  # exactly 150 is not over


def test_b1_text(b1, tmp_path):
    fill(tmp_path, hours=0.5)
    text = b1.render(b1.load_runs(tmp_path)[0])
    assert "| A0 | DEV |" in text and "| InceptionTime | RANDOM |" in text and "0.8150 ± 0.0129" in text
    assert "| InceptionTime | DEV | 0.8000 ± 0.0129 | 0.7000 ± 0.0000 | 0.6000 ± 0.0000 | none |" in text
    assert "Within the budget" in text and "+0.1000" in text and "× " not in text


def test_b1_stops_when_a_run_or_file_is_missing(b1, tmp_path, capsys):
    fill(tmp_path)
    (tmp_path / "A0_dev3_s0" / "env.txt").unlink()
    (tmp_path / "InceptionTime_random1_s0" / "metrics.json").unlink()
    assert b1.main(["--runs-root", str(tmp_path), "--out", str(tmp_path / "B1.md")]) == 1
    out = capsys.readouterr().out
    assert "A0_dev3_s0: missing env.txt" in out and "InceptionTime_random1_s0: missing metrics.json" in out
    assert not (tmp_path / "B1.md").exists()


def test_b1_writes_and_preview_does_not(b1, tmp_path):
    fill(tmp_path / "runs")
    assert b1.main(["--runs-root", str(tmp_path / "runs"), "--out", str(tmp_path / "B1.md"), "--preview"]) == 0
    assert not (tmp_path / "B1.md").exists()
    assert b1.main(["--runs-root", str(tmp_path / "runs"), "--out", str(tmp_path / "B1.md")]) == 0
    assert (tmp_path / "B1.md").read_text().startswith("# Table B1")


# ---------------------------------------------------------------------------------------------- G3.1 details (rule edges)
def test_pick_flights_matches_the_written_rule():
    import numpy as np
    ids = [5, 900, 17, 33, 4, 250, 8, 71, 400, 12] * 10
    ids = sorted(set(range(2000, 2200)))
    want = sorted(int(i) for i in np.random.default_rng(0).choice(ids, size=64, replace=False))
    assert g31.pick_flights(ids[::-1]) == want


class ConstModel(__import__("torch").nn.Module):
    """Always answers logit 1.0 (probability 0.73). It has a parameter so that the loop can run."""

    def __init__(self):
        super().__init__()
        self.w = __import__("torch").nn.Parameter(__import__("torch").zeros(1))
        self.config = {}

    def forward(self, inputs):
        import torch
        b = inputs["length"].shape[0]
        return {"binary_logit": torch.ones(b) + 0 * self.w, "issue_logits": torch.zeros(b, 19), "R": torch.zeros(b, 4)}


def test_overfit_accuracy_uses_the_half_threshold(monkeypatch, tmp_path):
    from tests.p3_synth import make_groups
    from train import train_ngafid as tt
    ds = SynthDS(n=64)
    pos = [i for i in ds.ids if ds.by_id[i]["y_binary"] == 1][:24]
    neg = [i for i in ds.ids if ds.by_id[i]["y_binary"] == 0][:8]
    ds.ids = pos + neg  # 24 before, 8 normal
    monkeypatch.setattr(tt, "fit", lambda *a, **k: {"steps": 5, "history": []})
    cfg = tt.config_from_constants(16, seed=0, max_steps=5, max_epochs=5)
    acc, _, n_pos = g31.overfit(ConstModel(), ds, make_groups(), cfg, tmp_path, "cpu")
    assert acc == pytest.approx(24 / 32) and n_pos == 24  # probability 0.73 counts as "before"


@pytest.mark.parametrize("acc,steps,want", [(0.95, 300, True), (0.9499, 300, False), (1.0, 299, False), (1.0, 300, True)])
def test_g31_pass_rule(g31_world, monkeypatch, acc, steps, want):
    monkeypatch.setattr(g31, "overfit", lambda *a, **k: (acc, {"steps": steps, "step_losses": [2.0, 1.0], "history": [{"seconds": 1.0}]}, 30))
    r = g31.run(out="out/x.json", device="cpu")
    assert r["pass"] is want and r["train_accuracy"] == acc


# ---------------------------------------------------------------------------------------------- start script, by behavior
def test_start_script_starts_the_launcher_and_refuses_a_second_one(tmp_path):
    import os
    import subprocess
    import time
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "run_p3a.sh").write_text((ROOT / "scripts" / "run_p3a.sh").read_text())
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    fake_py = bin_ / "fakepy"
    fake_py.write_text('#!/usr/bin/env bash\necho "launcher called with: $@"\n')
    pg = bin_ / "pgrep"
    pg.write_text('#!/usr/bin/env bash\nexit "${FAKE_PGREP:-1}"\n')
    inh = bin_ / "systemd-inhibit"
    inh.write_text('#!/usr/bin/env bash\necho "inhibit: $@"\nwhile [[ "$1" == --* ]]; do shift; done\nexec "$@"\n')
    for f in (fake_py, pg, inh):
        f.chmod(0o755)
    env = {**os.environ, "PATH": f"{bin_}:{os.environ['PATH']}", "FLEETSTATE_PY": str(fake_py)}
    r = subprocess.run(["bash", str(tmp_path / "scripts" / "run_p3a.sh")], capture_output=True, text=True, env=env)
    assert r.returncode == 0 and "started" in r.stdout
    log = tmp_path / "runs" / "_logs" / "launcher.log"
    for _ in range(50):
        if log.exists() and "launcher called" in log.read_text():
            break
        time.sleep(0.1)
    t = log.read_text()
    assert "inhibit: --what=sleep:idle:handle-lid-switch" in t and "launcher called with: -m train.run_table_p3a" in t
    r2 = subprocess.run(["bash", str(tmp_path / "scripts" / "run_p3a.sh")], capture_output=True, text=True, env={**env, "FAKE_PGREP": "0"})
    assert r2.returncode == 1 and "STOP" in r2.stdout


@pytest.mark.parametrize("projection,over", [(145.0, False), (155.0, True)])
def test_b1_budget_is_150(b1, tmp_path, projection, over):
    fill(tmp_path, hours=(projection - 10) / 81)
    s = b1.summary(b1.load_runs(tmp_path)[0])
    assert s["over_budget"] is over
    assert ("OVER the budget" in b1.render(b1.load_runs(tmp_path)[0])) is over


def test_b1_notes(b1, tmp_path):
    fill(tmp_path)
    runs, _ = b1.load_runs(tmp_path)
    runs["A0_dev0_s0"].update(stop_reason="max_epochs", best_epoch=28)
    runs["A0_dev1_s0"].update(stop_reason="max_epochs", best_epoch=24)
    t = b1.render(runs, {"A0": 16, "InceptionTime": 8})
    assert "## Notes" in t and "A0 16, InceptionTime 8" in t
    assert "stopped at the cap of 30 epochs: 2 of 16 (A0_dev0_s0, A0_dev1_s0)" in t
    assert "1 had the best epoch at 25 or later (A0_dev0_s0)" in t and "A0_dev1_s0)" in t
    assert "not given here" in b1.render(runs)
