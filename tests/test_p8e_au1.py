"""P8.18, R8.3 (DEC-65): Table AU1 and the flight-status file, from made-up folds."""
import copy
import json

import numpy as np
import pytest

from audit import p8e_au1 as au
from audit import p8e_core as core
from audit import run_clean as rc
from audit import status as st

from p8e_rig import C, SIG_DUR, SIG_OAT, TH, make_folds

CTRL = {"ok": True, "r8_2": {"oponly": {"auroc_by_fold": {"0": 0.555, "1": 0.561}, "auroc_mean": 0.558, "auroc_sd": 0.004, "n_folds": 2},
                              "mononly": {"auroc_by_fold": {"0": 0.814, "1": 0.842}, "auroc_mean": 0.828, "auroc_sd": 0.02, "n_folds": 2}},
        "fstar_reference": {"auroc_by_fold": {"0": 0.83, "1": 0.828}, "auroc_mean": 0.829, "auroc_sd": 0.001, "n_folds": 2}}
B1 = {"found": ["0.8120", "0.8220", "0.8067", "0.8200"], "missing": []}


def context(controls=CTRL, b1=B1):
    return {"thresholds": {**TH, "sha256": "ab" * 32, "locked_in": "locks/P8a.sha256"}, "constants": {"MIN_CLASS_FLIGHTS": 50, "ATTR_BAND": 0.05},
            "ig": {"rule": "gauss_legendre", "nodes": 64, "completeness_tol": 0.05}, "controls": controls, "b1_check": b1}


@pytest.fixture(scope="module")
def result():
    folds, _ = make_folds()
    return core.run_clean_audit(folds, C, TH, SIG_OAT, SIG_DUR, log=lambda s: None)


def test_au1_has_every_row_that_r8_3_lists(result):
    rec, _ = result
    t = au.to_markdown(rec, context())
    for needle in ("Leakage gap", "A0: RANDOM 0.8220 minus DEV 0.8120 = +0.0100", "InceptionTime: RANDOM 0.8200 minus DEV 0.8067 = +0.0132", "F*: not measured",
                   "Operational-only AUROC", "Monitoring-only AUROC", "mean 0.558", "mean 0.828", "F* on the same folds",
                   "Matched-pair drop", "R_eff", "Loudness", "z |", "Class audit", "pooled over four fold models", "Status of each DEV flight",
                   "Identity probe", "Not available", "predefined", "Folds by status", "flagged (probability >= 0.5)", "before-flights", "after-flights",
                   "How to read this", "locks/P8a.sha256", "gauss_legendre"):
        assert needle in t, needle
    for k in range(4):
        assert f"| {k} | 120 | 60 |" in t  # the per-fold rows (flights, before-flights)
    assert "Check against docs/results/B1.md: all four AUROC spellings" in t


def test_au1_lists_every_class_row_and_marks_the_ones_not_run(result):
    rec, _ = result
    t = au.to_markdown(rec, context())
    assert t.count("not run") >= 4  # class 3 in four folds
    for cl in (1, 2, 3):
        assert sum(1 for line in t.splitlines() if line.startswith(f"| {cl} | ")) >= 5  # four fold rows and the per-class summary row
    assert "INCONCLUSIVE (step 1)" in t


def test_au1_does_not_hide_a_missing_check(result):
    rec, _ = result
    t = au.to_markdown(rec, context(controls=None, b1={"found": ["0.8120"], "missing": ["0.8220", "0.8067", "0.8200"]}))
    assert "controls record could not be read" in t and "NOT found: 0.8220, 0.8067, 0.8200" in t
    assert "Check against docs/results/B1.md: not done" in au.to_markdown(rec, context(b1=None))


def test_au1_prints_inf_and_nan_without_failing(result):
    rec, _ = result
    r = copy.deepcopy(rec)
    r["folds"][0]["binary_task"]["stats"]["z"] = float("inf")
    r["folds"][0]["binary_task"]["stats"]["loudness"] = float("nan")
    t = au.to_markdown(r, context())
    assert "+inf" in t and "nan" in t


def test_au1_text_is_deterministic_and_the_notes_are_fixed(result):
    rec, _ = result
    assert au.to_markdown(rec, context()) == au.to_markdown(rec, context())
    t = au.to_markdown(rec, context())
    for n in au.NOTES:
        assert n in t
    assert len(au.NOTES) == 8 and "0.0114" in " ".join(au.NOTES)


def test_the_flight_status_csv_has_one_row_per_flight_sorted_by_id(result):
    rec, rows = result
    text = rc.flight_csv(rows)
    lines = text.strip().split("\n")
    assert lines[0] == "master_index,fold,y_binary,y_class,prob,m,status" and len(lines) == 1 + len(rows["master_index"]) == 1 + 480
    ids = [int(x.split(",")[0]) for x in lines[1:]]
    assert ids == sorted(ids) and len(set(ids)) == 480
    assert {x.split(",")[-1] for x in lines[1:]} <= set(core.STATUSES)
    rows2 = {k: np.array(v, dtype=object if k == "status" else None) for k, v in rows.items()}
    rows2["m"] = rows2["m"].astype(float)
    rows2["m"][0] = np.nan
    assert ",nan," in rc.flight_csv(rows2)


def test_the_record_with_its_context_is_json(result):
    rec, _ = result
    r = dict(rec)
    r["context"] = context()
    json.loads(json.dumps(r, sort_keys=True))
