"""P8.10, P8.11, G8.5 (DEC-62). `python -m audit.p8_instances` on seven toy runs made by train.train_p8c: from run directories to the two records.

A toy model and made-up flights, the real fit function, the real removal test, statistics, integrated gradients and record writers. Whether an instance is reliant depends on what
the toy runs learned, so most checks here are about the consistency of the records. The branch of the included instances is run for all seven by forcing the removal test (second test).
"""
import json
import shutil

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("data.datasets")
pytest.importorskip("train.train_ngafid")
yaml = pytest.importorskip("yaml")

import p8c_rig as rig  # noqa: E402
import p8c_toy as toy  # noqa: E402

from audit import p8_constants as pc  # noqa: E402
from audit import p8_instances as pi  # noqa: E402
from audit import p8_prep as pp  # noqa: E402
from audit import p8_suite as su  # noqa: E402
from train import train_p8c as tp  # noqa: E402
from utils.runlog import REPO_ROOT  # noqa: E402

C = pc.constants()
NO_PROFILE = 101  # a VAL flight without a profile: left out of the audit rows


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    """Seven toy runs, the F* fold-0 run (a copy of one of them), a flight table and a DTW file, in one root. Patches stay for the whole module."""
    mp = pytest.MonkeyPatch()
    root = tmp_path_factory.mktemp("root")
    h = toy.patch_world(mp)
    (root / "configs").mkdir()
    shutil.copy(REPO_ROOT / "configs" / "model_fstar.yaml", root / "configs" / "model_fstar.yaml")
    for name in su.ORDER:
        assert tp.main(["--instance", name, "--runs-root", str(root / "runs"), "--device", "cpu"]) == 0
    fstar = root / "runs" / "A1x_d64_m1_lr1e-3_dev0_s0"
    shutil.copytree(root / "runs" / "A1x_d64_m1_f5a_lr1e-3_dev0_s0", fstar)
    ctx = h["ctx"]
    ids = list(ctx["train"].ids) + list(ctx["val"].ids)
    table = rig.make_table(ids, no_profile=[NO_PROFILE])
    dtw = rig.make_dtw(ctx["val"].ids, table)
    cache = root / "runs" / "P8_cache"
    cache.mkdir(parents=True, exist_ok=True)
    np.savez(cache / "dtw_dev0.npz", **dtw)
    mp.setattr(pp, "load_table", lambda root_, out_dir: table)
    yield {"root": root, "ctx": ctx, "table": table}
    mp.undo()


def copy_root(made, tmp_path):
    new = tmp_path / "root2"
    shutil.copytree(made["root"], new)
    return new


def main(root):
    return pi.main(["--root", str(root), "--device", "cpu"])


def read(root):
    return (json.loads((root / pi.INSTANCES_JSON).read_text()), json.loads((root / pi.SUITE_JSON).read_text()))


def test_the_records_are_consistent(made, capsys):
    root = made["root"]
    rc = main(root)
    out = capsys.readouterr().out
    inst, suite = read(root)
    assert rc == 0 and inst["schema"] == "p8_instances/1" and suite["schema"] == "p8c_suite/1" and suite["ok"] is True and suite["reproduction_ok"] is True
    assert [e["id"] for e in inst["instances"]] == list(su.ORDER) and suite["problems"] == []
    d = C["REMOVAL_DROP_MIN"]
    for e in inst["instances"]:
        det = suite["detail"][e["id"]]
        rm = det["removal_test"]
        assert e["included"] == e["reliant"] == (round(rm["drop"], 12) >= d) and e["drop"] == rm["drop"] and e["expected"] == su.spec_of(e["id"])["expected"]
        assert rm["ba_with"] == det["fp32_val_with"]["ba"] and rm["ba_without"] == det["fp32_val_without"]["ba"] and "bf16" in rm
        assert det["reproduction_bf16"]["ok"] and det["reproduction_bf16"]["ids_equal_saved"]
        if e["included"]:
            assert all(np.isfinite(e[k]) for k in ("z", "r_eff", "loudness", "mp_drop", "m")) and e["n_before"] > 0
            assert det["statistics"]["n_left_out"] == 1 and det["m"]["n"] == e["n_before"] and 0.0 <= e["m"] <= 1.0
        else:
            assert e["z"] is None and e["m"] is None and "statistics" not in det
    assert suite["n_included"] == sum(e["included"] for e in inst["instances"]) and suite["included_ids"] == [e["id"] for e in inst["instances"] if e["included"]]
    # no controls record in this root: G8.5 is not met, the suite part is
    assert suite["g85"]["ok"] is False and suite["g85"]["controls_ok"] is None and suite["g85"]["suite_runs_complete"] == 7 and suite["g85"]["removal_tests_written"] == 7
    assert suite["f8"]["id"] == "F8" and suite["f8"]["used_in_calibration"] is False and "val_auroc_recorded" in suite["f8"]
    assert suite["sigmas"]["median_duration_fold_train"] == made["ctx"]["median_duration"] and suite["constants"]["REMOVAL_DROP_MIN"] == 0.05
    assert "G8.5: NOT YET / FAIL" in out and "reproduction of the runs' own records: all 7 ok" in out


def test_all_seven_instances_get_their_statistics_when_all_are_reliant(made, tmp_path, monkeypatch):
    root = copy_root(made, tmp_path)
    real = pi.removal_test

    def forced(*a, **k):
        r = dict(real(*a, **k))
        r["reliant"] = True
        return r

    monkeypatch.setattr(pi, "removal_test", forced)
    (root / "docs" / "results").mkdir(parents=True, exist_ok=True)
    (root / pi.CONTROLS_JSON).write_text(json.dumps({"schema": "p8b_controls/1", "ok": True, "n_complete": 4}))
    assert main(root) == 0
    inst, suite = read(root)
    assert suite["n_included"] == 7 and suite["g85"]["ok"] is True and suite["g85"]["controls_ok"] is True
    ctx = made["ctx"]
    for e in inst["instances"]:
        det = suite["detail"][e["id"]]
        st, m = det["statistics"], det["m"]
        assert st["n_rows"] == st["n_set"] - 1 and st["n_before"] + st["n_after"] == st["n_rows"] and st["n_perm"] == 200 and st["k"] == 3
        assert e["n_before"] == st["n_before"] == m["n"] and np.isfinite([st["z"], st["r_eff"], st["loudness"], st["mp_drop"], e["m"]]).all()
        cnt = su.counts(su.spec_of(e["id"]), ctx)["val"]
        assert st["n_set"] == cnt["n_kept"]
        assert det["oat_shift_raw_before"] == (su.spec_of(e["id"])["k"] * ctx["sigma_oat"] if e["id"].startswith("F5") else 0.0)
        assert m["n_completeness_defined"] == m["n"] and m["tolerance"] == 0.05
    # the cache files for the weights and for m are there, and a second call gives the same records byte for byte
    assert (root / "runs/P8_cache/suite_F5a.npz").is_file() and (root / "runs/P8_cache/suite_m_F7c.npz").is_file()
    a, b = (root / pi.INSTANCES_JSON).read_bytes(), (root / pi.SUITE_JSON).read_bytes()
    t = json.loads(b)["seconds"]
    assert main(root) == 0
    assert (root / pi.INSTANCES_JSON).read_bytes() == a
    s2 = json.loads((root / pi.SUITE_JSON).read_text())
    s1 = json.loads(b)
    for k in ("seconds",):
        s1.pop(k), s2.pop(k)
    for n in su.ORDER:
        for blk in ("statistics", "m"):
            s1["detail"][n][blk].pop("seconds", None), s2["detail"][n][blk].pop("seconds", None)
    assert s1 == s2
    # calibrate.py takes the file as it is
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import calibrate as cal

    text, rec = cal.build(root / pi.INSTANCES_JSON, C)
    assert rec["calibrated"] is True and rec["n_included"] == 7 and rec["n_combinations"] == 324


def test_a_run_that_is_missing_stops_the_record_and_names_it(made, tmp_path, capsys):
    root = copy_root(made, tmp_path)
    shutil.rmtree(root / "runs" / "A1x_d64_m1_f7b_lr1e-3_dev0_s0")
    assert main(root) == 1
    inst, suite = read(root)
    assert suite["ok"] is False and suite["g85"]["suite_runs_complete"] == 6 and any("F7b" in p for p in suite["problems"])
    assert all(e["z"] is None for e in inst["instances"])  # no statistics were made
    assert "PROBLEM" in capsys.readouterr().out


def test_a_run_that_does_not_reproduce_stops_before_any_statistic(made, tmp_path):
    root = copy_root(made, tmp_path)
    p = root / "runs" / "A1x_d64_m1_f6_lr1e-3_dev0_s0" / "val_predictions.npz"
    f = dict(np.load(p))
    f["prob"] = 1.0 - f["prob"]  # as if the run had been judged on other predictions
    np.savez(p, **f)
    assert main(root) == 1
    inst, suite = read(root)
    assert suite["ok"] is False and suite["reproduction_ok"] is False and suite["detail"]["F6"]["reproduction_bf16"]["ok"] is False
    assert all(e["z"] is None for e in inst["instances"])


def test_a_config_that_is_not_the_one_of_this_program_is_a_problem(made, tmp_path):
    root = copy_root(made, tmp_path)
    p = root / "runs" / "A1x_d64_m1_f5c_lr1e-3_dev0_s0" / "config.yaml"
    cfg = yaml.safe_load(p.read_text())
    cfg["planted"]["k"] = 3.0
    p.write_text(yaml.safe_dump(cfg))
    assert main(root) == 1
    _, suite = read(root)
    assert any("F5c" in x and "planting numbers" in x for x in suite["problems"])


def test_other_weights_stop_the_use_of_the_cache(made, tmp_path):
    root = copy_root(made, tmp_path)
    assert main(root) in (0, 1)
    p = root / "runs" / "A1x_d64_m1_f7a_lr1e-3_dev0_s0" / "best.pt"
    sd = torch.load(p, weights_only=True)
    k = next(iter(sd))
    sd[k] = sd[k] + 1.0
    torch.save(sd, p)
    with pytest.raises(RuntimeError, match="other weights"):
        main(root)
