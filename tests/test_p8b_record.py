"""R8.2 and the control-run part of G8.5 (DEC-61): audit/p8_controls.py. Made-up run folders; no training."""
import json
import math

import pytest

yaml = pytest.importorskip("yaml")
pytest.importorskip("train.train_p8")

from audit import p8_controls as pcn  # noqa: E402
from train import train_p8 as tp  # noqa: E402

OP = [18, 19, 20, 21, 22]
MIX = [6, 9]
MON = [i for i in range(23) if i not in OP and i not in MIX]
GROUPS = {"operational": OP, "monitoring": MON, "mixed": MIX}
SPEC = {"model": "A1x_d64_m1", "lr": 0.001, "batch_size": 16, "n_params": 208980}
FIT = {"lr": 0.001, "batch_size": 16, "seed": 0, "weight_decay": 0.01, "warmup_fraction": 0.05, "grad_clip": 1.0, "max_epochs": 30, "patience": 5,
       "precision": "bf16", "w_binary": 1.0, "w_issue": 1.0, "num_workers": 0, "max_steps": None}
MODEL_CFG = {"model": "A1x_d64_m1", "group_sizes": {"operational": 5, "monitoring": 16, "mixed": 2}, "d_model": 64, "backend": "fused"}


def fstar_config():
    return {"task": "P3.3", "model": "A1x_d64_m1", "kind": "dev", "fit_config": dict(FIT), "model_config": dict(MODEL_CFG)}


def control_config(variant, fold, **over):
    v = tp.VARIANTS[variant]
    cfg = {"task": v["task"], "decision": "DEC-61", "model": "A1x_d64_m1", "variant": variant, "kind": "dev", "fold": fold, "smoke": False,
           "fit_config": dict(FIT, num_workers=2), "model_config": dict(MODEL_CFG), "masked_channel_ids": tp.mask_channel_ids(variant, GROUPS),
           "zero_phase": bool(v["zero_phase"]), "limits": {"train": None, "val": None}}
    cfg.update(over)
    return cfg


def write_run(root, rid, cfg, auroc=None, **extra):
    d = root / "runs" / rid
    d.mkdir(parents=True)
    (d / "config.yaml").write_text(yaml.safe_dump(cfg))
    if auroc is not None:
        m = {"val": {"auroc": auroc, "balanced_accuracy": auroc - 0.1, "f1": 0.5, "macro_f1": 0.1, "n": 2289, "n_positive": 1166}, "epochs_run": 12, "best_epoch": 7,
             "stop_reason": "early_stop", "n_params": 208980, "train_gpu_hours": 1.5, "peak_gpu_mb": 4000.0}
        m.update(extra)
        (d / "metrics.json").write_text(json.dumps(m))
        (d / "best.pt").write_bytes(b"weights-" + rid.encode())
    return d


def populate(root, aurocs, fstar=(0.8113, 0.8467)):
    for f in (0, 1):
        write_run(root, f"A1x_d64_m1_lr1e-3_dev{f}_s0", fstar_config(), fstar[f])
        for v in ("oponly", "mononly"):
            if aurocs.get((v, f)) is not None:
                write_run(root, tp.run_id(SPEC, v, f), control_config(v, f), aurocs[(v, f)])


FULL = {("oponly", 0): 0.70, ("oponly", 1): 0.74, ("mononly", 0): 0.60, ("mononly", 1): 0.62}


def test_mean_sd_uses_the_sample_sd_and_skips_non_finite():
    m, sd, n = pcn.mean_sd([0.70, 0.74])
    assert m == pytest.approx(0.72) and sd == pytest.approx(math.sqrt(0.0008)) and n == 2
    assert pcn.mean_sd([0.7]) == (0.7, None, 1)
    assert pcn.mean_sd([]) == (None, None, 0)
    assert pcn.mean_sd([0.7, float("nan"), None])[2] == 1


def test_a_config_that_matches_has_no_problem():
    for v in ("oponly", "mononly"):
        assert pcn.config_problems(control_config(v, 0), fstar_config(), v, 0, 0, GROUPS) == []


@pytest.mark.parametrize("over,word", [
    ({"variant": "mononly"}, "variant"), ({"fold": 1}, "fold"), ({"smoke": True}, "smoke"), ({"masked_channel_ids": [1, 2]}, "masked_channel_ids"),
    ({"zero_phase": True}, "zero_phase"), ({"limits": {"train": 64, "val": None}}, "limits"), ({"model": "A0"}, "model"),
    ({"model_config": {"model": "A1x_d64_m1", "backend": "ref"}}, "model_config"), ({"task": "P8.3"}, "task"),
])
def test_each_deviation_is_named(over, word):
    cfg = control_config("oponly", 0)
    cfg.update(over)
    p = pcn.config_problems(cfg, fstar_config(), "oponly", 0, 0, GROUPS)
    assert p and any(word in x for x in p), p


def test_a_different_fit_config_or_seed_is_named_but_num_workers_is_not():
    cfg = control_config("oponly", 0)
    cfg["fit_config"]["lr"] = 0.0003
    cfg["fit_config"]["seed"] = 1
    p = " ".join(pcn.config_problems(cfg, fstar_config(), "oponly", 0, 0, GROUPS))
    assert "lr" in p and "seed" in p
    ok = control_config("oponly", 0)
    ok["fit_config"]["num_workers"] = 7
    assert pcn.config_problems(ok, fstar_config(), "oponly", 0, 0, GROUPS) == []


def test_missing_fstar_config_is_a_problem():
    assert any("F*" in x for x in pcn.config_problems(control_config("oponly", 0), None, "oponly", 0, 0, GROUPS))


def test_full_record(tmp_path):
    populate(tmp_path, FULL)
    rows = [pcn.run_row(tmp_path, SPEC, v, f, 0, GROUPS) for f in (0, 1) for v in ("oponly", "mononly")]
    rec = pcn.build_record(rows, {0: pcn.fstar_auroc(tmp_path, SPEC, 0), 1: pcn.fstar_auroc(tmp_path, SPEC, 1)})
    assert rec["ok"] is True and rec["n_complete"] == 4 and rec["problems"] == [] and rec["g8_5_controls"]["ok"] is True
    assert rec["r8_2"]["oponly"]["auroc_mean"] == pytest.approx(0.72) and rec["r8_2"]["oponly"]["auroc_sd"] == pytest.approx(math.sqrt(0.0008)) and rec["r8_2"]["oponly"]["n_folds"] == 2
    assert rec["r8_2"]["mononly"]["auroc_mean"] == pytest.approx(0.61) and rec["r8_2"]["mononly"]["task"] == "P8.3"
    assert rec["fstar_reference"]["auroc_by_fold"] == {"0": 0.8113, "1": 0.8467}
    assert rec["runs"][0]["run_id"] == "A1x_d64_m1_oponly_lr1e-3_dev0_s0" and len(rec["runs"][0]["best_pt_sha256"]) == 64
    txt = pcn.format_table(rec)
    assert "G8.5 (controls part): PASS" in txt and "R8.2 oponly" in txt and "0.7200" in txt
    json.dumps(rec)


def test_incomplete_record_is_not_ok_and_still_reports(tmp_path):
    populate(tmp_path, {("oponly", 0): 0.70, ("mononly", 0): 0.60})
    rows = [pcn.run_row(tmp_path, SPEC, v, f, 0, GROUPS) for f in (0, 1) for v in ("oponly", "mononly")]
    rec = pcn.build_record(rows, {0: 0.8113, 1: 0.8467})
    assert rec["ok"] is False and rec["n_complete"] == 2
    assert rec["r8_2"]["oponly"]["n_folds"] == 1 and rec["r8_2"]["oponly"]["auroc_sd"] is None
    assert any("not complete" in p for p in rec["problems"])
    assert "NOT YET / FAIL" in pcn.format_table(rec)


def test_a_run_with_the_wrong_mask_makes_the_record_not_ok(tmp_path):
    populate(tmp_path, FULL)
    d = tmp_path / "runs" / tp.run_id(SPEC, "mononly", 1)
    cfg = yaml.safe_load((d / "config.yaml").read_text())
    cfg["masked_channel_ids"] = tp.mask_channel_ids("oponly", GROUPS)
    (d / "config.yaml").write_text(yaml.safe_dump(cfg))
    rows = [pcn.run_row(tmp_path, SPEC, v, f, 0, GROUPS) for f in (0, 1) for v in ("oponly", "mononly")]
    rec = pcn.build_record(rows, {0: 0.8113, 1: 0.8467})
    assert rec["ok"] is False and rec["n_complete"] == 4 and any("masked_channel_ids" in p for p in rec["problems"])


def test_a_run_with_the_wrong_parameter_count_is_named(tmp_path):
    populate(tmp_path, FULL)
    write_run(tmp_path, "A1x_d64_m1_oponly_lr1e-3_dev9_s0", control_config("oponly", 9), 0.5, n_params=1)  # not read; shows write_run works
    d = tmp_path / "runs" / tp.run_id(SPEC, "oponly", 0)
    m = json.loads((d / "metrics.json").read_text())
    m["n_params"] = 135188
    (d / "metrics.json").write_text(json.dumps(m))
    row = pcn.run_row(tmp_path, SPEC, "oponly", 0, 0, GROUPS)
    assert any("n_params" in p for p in row["problems"])


def test_write_json_atomic_and_schema(tmp_path):
    rec = pcn.build_record([], {})
    pcn.write_json_atomic(tmp_path / "x" / "r.json", rec)
    assert json.loads((tmp_path / "x" / "r.json").read_text())["schema"] == "p8b_controls/1"
    assert not (tmp_path / "x" / "r.json.tmp").exists()
