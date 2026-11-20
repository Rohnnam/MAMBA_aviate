"""P10.2. The epoch count: scripts/p10_epochs.py (DEC-74 (b)). Made-up metrics files in a temporary folder, except where the real four best epochs are named."""
import json
import shutil
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import p10_epochs as pe  # noqa: E402

REAL = {0: (22, 27, "early_stop"), 1: (21, 26, "early_stop"), 2: (28, 30, "max_epochs"), 3: (18, 23, "early_stop")}  # the four F* DEV-fold runs, from the P10 context bundle


def make_root(tmp_path, runs=REAL, seed=0, model="A1x_d64_m1", lr=1.0e-3):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "model_fstar.yaml").write_text(yaml.safe_dump({"model": model, "lr": lr, "batch_size": 16}))
    for k, (b, e, s) in runs.items():
        rid = f"{model}_lr{pe.lr_tag(lr)}_dev{k}_s0"
        d = tmp_path / "runs" / rid
        d.mkdir(parents=True)
        (d / "metrics.json").write_text(json.dumps({"run_dir": rid, "fit_config": {"seed": seed}, "best_epoch": b, "epochs_run": e, "stop_reason": s}))
    return tmp_path


def test_run_ids_are_the_four_names_of_the_real_runs():
    assert pe.run_ids({"model": "A1x_d64_m1", "lr": 0.001}) == [f"A1x_d64_m1_lr1e-3_dev{k}_s0" for k in range(4)]


@pytest.mark.parametrize("values, med, count", [
    ([22, 21, 28, 18], 21.5, 22),   # the real values
    ([21, 22, 28, 18], 21.5, 22),
    ([1, 2, 3, 4], 2.5, 3),          # half up; Python's round(2.5) is 2
    ([2, 3, 3, 4], 3.0, 3),
    ([20, 20, 20, 21], 20.0, 20),
    ([5, 9, 7], 7.0, 7),             # odd length
    ([10, 11], 10.5, 11),
    ([10, 12], 11.0, 11),
])
def test_median_half_up(values, med, count):
    m, c = pe.median_half_up(values)
    assert float(m) == med and c == count


def test_rule_is_not_python_round():
    assert round(2.5) == 2 and pe.median_half_up([1, 2, 3, 4])[1] == 3


def test_real_values_give_22_with_both_conventions():
    m, c = pe.median_half_up([22, 21, 28, 18])
    assert c == 22 and round(float(m)) == 22  # half up and half to even agree here, so the convention cannot change the count


def test_compute_and_write_once(tmp_path):
    root = make_root(tmp_path)
    rec = pe.compute(root)
    assert rec["epochs"] == 22 and rec["median"] == 21.5 and rec["best_epochs"] == [22, 21, 28, 18]
    assert [r["run_id"] for r in rec["runs"]] == pe.run_ids({"model": "A1x_d64_m1", "lr": 0.001})
    assert pe.write_once(root, rec) == "written"
    assert pe.write_once(root, rec) == "same"
    assert json.loads((root / pe.OUT).read_text())["epochs"] == 22
    assert pe.main(["--root", str(root), "--check"]) == 0


def test_a_second_write_that_differs_stops(tmp_path):
    root = make_root(tmp_path)
    pe.write_once(root, pe.compute(root))
    m = root / "runs" / "A1x_d64_m1_lr1e-3_dev0_s0" / "metrics.json"
    d = json.loads(m.read_text())
    d["best_epoch"] = 5
    m.write_text(json.dumps(d))
    with pytest.raises(pe.Stop):
        pe.write_once(root, pe.compute(root))
    assert pe.main(["--root", str(root), "--check"]) == 1
    assert json.loads((root / pe.OUT).read_text())["epochs"] == 22  # the file was not touched


def test_main_prints_and_writes_nothing_without_flag(tmp_path, capsys):
    root = make_root(tmp_path)
    assert pe.main(["--root", str(root)]) == 0
    assert "epoch count 22" in capsys.readouterr().out
    assert not (root / pe.OUT).exists()


@pytest.mark.parametrize("what", ["missing_run", "bad_seed", "bool_epoch", "float_epoch", "zero_epoch", "epochs_run_below", "wrong_run_dir", "missing_config"])
def test_bad_inputs_stop(tmp_path, what):
    root = make_root(tmp_path)
    m = root / "runs" / "A1x_d64_m1_lr1e-3_dev2_s0" / "metrics.json"
    d = json.loads(m.read_text())
    if what == "missing_run":
        shutil.rmtree(m.parent)
    elif what == "bad_seed":
        d["fit_config"]["seed"] = 1
    elif what == "bool_epoch":
        d["best_epoch"] = True
    elif what == "float_epoch":
        d["best_epoch"] = 21.5
    elif what == "zero_epoch":
        d["best_epoch"] = 0
    elif what == "epochs_run_below":
        d["epochs_run"] = 10
    elif what == "wrong_run_dir":
        d["run_dir"] = "something_else"
    elif what == "missing_config":
        (root / "configs" / "model_fstar.yaml").unlink()
    if what not in ("missing_run", "missing_config"):
        m.write_text(json.dumps(d))
    with pytest.raises(pe.Stop):
        pe.compute(root)
    assert pe.main(["--root", str(root), "--write"]) == 1
    assert not (root / pe.OUT).exists()


def test_only_best_epoch_is_read(tmp_path):
    """No metric is read: other values in the val part of the metrics files give the same count."""
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    make_root(a)
    make_root(b)
    for k in range(4):
        m = b / "runs" / f"A1x_d64_m1_lr1e-3_dev{k}_s0" / "metrics.json"
        d = json.loads(m.read_text())
        d["val"] = {"auroc": 0.1 * k}
        m.write_text(json.dumps(d))
    assert pe.compute(a)["epochs"] == pe.compute(b)["epochs"] == 22


def test_the_script_and_the_runner_use_the_same_rule():
    sys.path.insert(0, str(ROOT))
    from train import train_p10 as tp

    import random
    rng = random.Random(7)
    for _ in range(200):
        vals = [rng.randint(1, 30) for _ in range(rng.choice([3, 4, 4, 4, 5]))]
        assert tp._count_from(vals) == pe.median_half_up(vals)[1]
