"""P5.14, Table E1 (scripts/make_e1.py) on fake run files that are made from the run list of the code."""
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("make_e1", ROOT / "scripts" / "make_e1.py")
e1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(e1)


def fake_runs(root, shift=0.0):
    """AUROC = 0.80 + 0.01 * fold + 0.001 * seed + shift (+ 0.02 for A0). The set of runs is the one of make_e1.run_sets."""
    sets, seeds, _ = e1.run_sets()
    for label, items in [*sets.items(), ("seeds", seeds)]:
        for rid, fold, seed in items:
            d = Path(root) / rid
            d.mkdir(parents=True, exist_ok=True)
            au = 0.80 + 0.01 * fold + 0.001 * seed + shift + (0.02 if label == "A0" else 0.0)
            m = {"val": {"auroc": au, "balanced_accuracy": au - 0.1, "f1": au - 0.2, "macro_f1": None if label != "A0" else 0.3}, "n_params": 133000 if label == "A0" else 209000,
                 "best_epoch": 10, "epochs_run": 15, "stop_reason": "early_stop", "fit_config": {"batch_size": 32 if label == "A0" else 16}}
            if label != "A0":
                m["train_gpu_hours"] = 1.0
            (d / "metrics.json").write_text(json.dumps(m))


def test_the_run_list_is_the_one_of_the_plan_changes():
    sets, seeds, names = e1.run_sets()
    assert [len(sets[k]) for k in e1.ORDER] == [4, 2, 2, 1, 1, 4] and len(seeds) == 2
    assert names["fstar"] == "A1x_d64_m1" and [r[0] for r in seeds] == ["A1x_d64_m1_lr1e-3_dev0_s1", "A1x_d64_m1_lr1e-3_dev0_s2"]
    assert sets["A2"][0][0] == "A2x_d64_w512_m1_lr1e-3_dev0_s0" and sets["A3"][0][0] == "A3x_d64_w512_m1_lr1e-3_dev0_s0"
    assert [r[0] for r in sets["F*"]][:2] == [r[0] for r in sets["A1"]]  # F* is A1: its runs on folds 0 and 1 are the A1 runs


def test_the_table(tmp_path):
    fake_runs(tmp_path / "runs")
    assert e1.main(["--runs-root", str(tmp_path / "runs"), "--out-dir", str(tmp_path / "out")]) == 0
    md = (tmp_path / "out" / "E1.md").read_text()
    res = json.loads((tmp_path / "out" / "E1.json").read_text())
    a0 = [0.82 + 0.01 * k for k in range(4)]
    assert f"{np.mean(a0):.4f} ± {np.std(a0, ddof=1):.4f}" in md
    assert all(abs(v + 0.02) < 1e-12 for v in res["fstar_minus_a0"]["per_fold"].values()) and res["fstar_minus_a0"]["folds_higher"] == 0
    assert "F* is higher in 0 of 4 folds" in md
    assert "(one run)" in md  # A2 and A3 have one run
    assert res["fstar_seeds_fold0"]["seeds"] == [0, 1, 2] and abs(res["fstar_seeds_fold0"]["auroc"][2] - 0.802) < 1e-12
    assert "Rule I as run" in md and "Disclosure (R8)" in md and "A3 on fold 1 was never run" in md
    assert "| A1 |" in md and "| A1p |" in md and "| F* |" in md and "| Model | fold 0 | fold 1 | fold 2 | fold 3 |" in md
    assert "32" in md and "16" in md  # batch sizes from fit_config
    assert "Batch sizes by row: A0: 32; A1/A1p/A2/A3/F*: 16." in md  # the sentence is made from the data, by row
    assert "differ by 0.0020 AUROC between the best and the worst" in md
    assert all(isinstance(r["n_params"], list) for r in res["rows"].values())


def test_a_missing_run_stops(tmp_path, capsys):
    fake_runs(tmp_path / "runs")
    (tmp_path / "runs" / "A0_dev3_s0" / "metrics.json").unlink()
    assert e1.main(["--runs-root", str(tmp_path / "runs"), "--out-dir", str(tmp_path / "out")]) == 2
    assert "A0_dev3_s0" in capsys.readouterr().out and not (tmp_path / "out" / "E1.md").exists()


def test_no_script_has_the_name_of_a_standard_module():
    import sys

    std = set(getattr(sys, "stdlib_module_names", ())) | set(sys.builtin_module_names)
    assert not ({p.stem for p in (ROOT / "scripts").glob("*.py")} & std)
