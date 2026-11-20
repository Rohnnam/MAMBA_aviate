"""P9D: grounding/g1.py makes docs/results/G1.md from made-up records in a temporary folder (the real records and the real yaml files are not read here; DEC-72)."""
import copy
import hashlib
import json
import shutil
from pathlib import Path

import pytest
import yaml

from grounding import g1

ROOT = Path(__file__).resolve().parents[1]
NAMES = [f"class {k}" for k in range(1, 20)]


def entry(k, **kw):
    e = {"class": NAMES[k - 1], "ata_chapter": "85 Reciprocating Engine", "poh_section": "7", "poh_page": "7-19", "expected_channels": ["E1 RPM"],
         "ntsb_codes": ["F:01.05.85"], "verified": True}
    e.update(kw)
    return e


def put_json(root, rel, d):
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d, indent=1, sort_keys=True), encoding="utf-8")


def put_yaml(root, rel, d):
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(d, sort_keys=False), encoding="utf-8")


def make_root(tmp_path, entries=None, env=None, counts_text='{"made": "up"}'):
    root = tmp_path / "repo"
    (root / "configs").mkdir(parents=True)
    shutil.copy(ROOT / "configs" / "channels_ngafid.yaml", root / "configs" / "channels_ngafid.yaml")
    entries = entries if entries is not None else [entry(k) for k in range(1, 20)]
    put_yaml(root, g1.FILE_MAP, {"entries": entries})
    put_yaml(root, g1.FILE_ENV, env if env is not None else {
        "schema": "envelopes_c172s/1", "enabled": True, "source_document": "made-up document",
        "limits": [{"channel": "E1 OilT", "kind": "max", "value": 245, "unit": "degF", "poh_section": "2", "poh_page": "2-5"},
                   {"channel": "E1 OilP", "kind": "min", "value": 20, "unit": "psi", "poh_section": "2", "poh_page": "2-5", "min_duration_s": 3}]})
    (root / g1.FILE_COUNTS).parent.mkdir(parents=True, exist_ok=True)
    (root / g1.FILE_COUNTS).write_text(counts_text, encoding="utf-8")
    sha = hashlib.sha256(counts_text.encode("utf-8")).hexdigest()
    cells = [{"procedure": "lac", "variant": "v1", "mean_coverage": 0.9, "sd_coverage": 0.01, "min_coverage": 0.8, "max_coverage": 1.0, "in_window": True},
             {"procedure": "aps", "variant": "v2", "mean_coverage": 0.8999, "sd_coverage": 0.02, "min_coverage": 0.7, "max_coverage": 1.0, "in_window": True}]
    put_json(root, g1.REC_G91, {"ok": True, "window": [0.88, 0.92], "n_trials": 1000, "cells": cells})
    put_json(root, g1.REC_SCORES, {"per_fold": [{"fold": k, "ok": True, "reproduction": {"max_abs_dlogit": 0.0, "max_abs_dR": 1e-06},
                                                 "issue_head_on_before_flights": {"n_before": 100 + k, "top1_accuracy": 0.41}} for k in range(2)]})
    fold = {"fold": 0, "n": 50, "qhat": 0.5, "coverage": 0.8, "both_rate": 0.25, "single_rate": 0.75, "empty_rate": 0.0, "mean_size": 4.5}
    put_json(root, g1.REC_CONF, {
        "alpha": 0.1, "reading": "RECORD values, not gates. Made-up reading.",
        "ncmapss_eval_R9_1": {"target_coverage": 0.9, "coverage_eval": 0.8, "n_eval": 202, "eval_units": [11, 14], "mean_interval_width": 28.5, "rmse_eval": 10.5, "rmse_val": 8.25,
                              "note": "made-up note", "per_unit": [{"unit": 11, "n": 100, "coverage": 0.75, "mean_width": 28.5}, {"unit": 14, "n": 102, "coverage": 0.85, "mean_width": 28.5}]},
        "ngafid_leave_one_fold_out_dev": {
            "lac_binary": {"per_fold": [fold], "pooled": dict(fold, n=999)},
            "aps_issue": {"per_fold": [fold], "pooled": dict(fold, n=998, mean_size=9.125), "per_class": [{"class": k, "n": 10 * k, "coverage": 0.5} for k in range(1, 20)]}}})
    put_json(root, g1.FILE_CAL, {"alpha": 0.1, "ngafid": {"lac_binary": {"qhat": 0.875, "n_cal": 9156}, "aps_issue": {"qhat": 0.99, "n_cal": 4479}}, "ncmapss_rul": {"qhat": 28.5, "n_cal": 145}})
    classes = [{"target_class": k, "class": e["class"], "ntsb_codes": list(e["ntsb_codes"]), "n_events": 100 + k} for k, e in enumerate(entries, start=1)]
    put_json(root, g1.REC_NTSB, {
        "counts_file_sha256": sha, "classes": classes,
        "database": {"file": "avall.zip", "bytes": 123, "sha256": "ab" * 32, "zip_member_date": "2026-11-01", "downloaded": "2026-11-20", "page_date": None, "event_years_in_file": [2008, 2026]},
        "rule": {"id": "rule/1", "text": "Made-up rule.", "n_aircraft_records": 77, "n_events": 70},
        "sensitivity_to_the_rule": {"primary": {"n_aircraft_records": 77, "n_events": 70, "events_per_class": list(range(1, 20))}},
        "unmapped_power_plant_and_propeller_nodes": {"nodes": {"01.05.71.00": {"n_aircraft_records": 9, "example_text": "x"}}}})
    return root


OK = (True, "12 passed")


def text(root, g94=OK):
    return g1.build(root, g94=g94)


def test_the_numbers_are_the_numbers_of_the_records(tmp_path):
    t = text(make_root(tmp_path))
    for s in ("EVAL coverage 0.8000 over 202 cycles of units 11, 14", "mean interval width 28.500", "RMSE on EVAL 10.500, on VAL 8.250", "is below the target",
              "| 11 | 100 | 0.7500 | 28.500 |", "mean coverage 0.8999 to 0.9000, window [0.88, 0.92], 1000 trials per cell",
              "The mean set size is 9.125 of 19 classes.", "| LAC binary flag | 0.8750 | 9156 |", "| APS issue class | 0.9900 | 4479 |", "| RUL absolute residual | 28.5000 | 145 |", "(grounding/calibration.json; alpha 0.1)", "| pooled | 999 |  | 0.8000 | 25.0% | 75.0% | 0.0% |",
              "| 1 | 101 | 0.4100 | 0.0 | 1e-06 | yes |",
              "| 7 | class 7 | 85 Reciprocating Engine | 7 | 7-19 | 1 | F:01.05.85 | 107 | yes |",
              "the .mdb inside is dated 2026-11-01; downloaded 2026-11-20; page date not given; events 2008 to 2026",
              "| primary | 77 | 70 | 1 | 2 | 3 |", "| 01.05.71.00 | 9 |"):
        assert s in t, s


def test_a_changed_record_changes_the_number_and_the_words_that_depend_on_it(tmp_path):
    root = make_root(tmp_path)
    p = root / g1.REC_CONF
    d = json.loads(p.read_text())
    d["ncmapss_eval_R9_1"]["coverage_eval"] = 0.95
    p.write_text(json.dumps(d))
    t = text(root)
    assert "EVAL coverage 0.9500 over 202 cycles" in t and "is at or above the target" in t and "0.8000 over 202" not in t


def test_the_gates(tmp_path):
    t = text(make_root(tmp_path))
    assert "| G9.1 | PASS |" in t and "| G9.2 | PASS | grounding/issue_map.yaml: 19 of 19 entries have verified: true; 19 entries have a POH section and page; shape problems: 0 |" in t
    assert "| G9.3 | PASS | grounding/envelopes_c172s.yaml: enabled true, 2 limits |" in t and "| G9.4 | PASS | tests/test_p9a_report_fields.py: 12 passed |" in t
    assert "FB9.1 (envelopes disabled) is not used" in t
    root = make_root(tmp_path / "b", entries=[entry(k, verified=(k != 3)) for k in range(1, 20)])
    t = text(root)
    assert "| G9.2 | FAIL |" in t and "18 of 19 entries have verified: true" in t and "entry 3: verified is not true" in t
    t = text(make_root(tmp_path / "c"), g94=(False, "not passed (exit code 1)"))
    assert "| G9.4 | FAIL | tests/test_p9a_report_fields.py: not passed (exit code 1) |" in t


def test_the_envelope_cases(tmp_path):
    base = {"schema": "envelopes_c172s/1", "source_document": "", "limits": []}
    t = text(make_root(tmp_path / "a", env=dict(base, enabled=False)))
    assert "| G9.3 | PASS |" in t and "FB9.1 (envelopes disabled) is used" in t and "No limit is entered." in t
    t = text(make_root(tmp_path / "b", env=dict(base, enabled=True)))
    assert "| G9.3 | FAIL |" in t and "no limit is entered" in t
    t = text(make_root(tmp_path / "c"))
    assert "| E1 OilT | max | 245 | degF | 2 | 2-5 | 1.0 |" in t and "| E1 OilP | min | 20 | psi | 2 | 2-5 | 3 |" in t


def test_the_same_inputs_give_the_same_bytes_and_the_text_has_no_date(tmp_path):
    root = make_root(tmp_path)
    a, b = text(root), text(root)
    assert a == b and a.endswith("\n") and "\r" not in a
    assert "Made by `python -m grounding.g1`" in a


def test_a_missing_record_stops_and_names_it(tmp_path):
    root = make_root(tmp_path)
    (root / g1.REC_G91).unlink()
    with pytest.raises(g1.Stop, match="docs/results/P9_g91.json is missing"):
        text(root)


def test_a_record_without_the_key_stops(tmp_path):
    root = make_root(tmp_path)
    p = root / g1.REC_NTSB
    d = json.loads(p.read_text())
    del d["rule"]
    p.write_text(json.dumps(d))
    with pytest.raises(g1.Stop, match="the key rule is missing"):
        text(root)


def test_a_counts_file_changed_after_its_record_stops(tmp_path):
    root = make_root(tmp_path)
    (root / g1.FILE_COUNTS).write_text('{"made": "different"}', encoding="utf-8")
    with pytest.raises(g1.Stop, match="changed after the record"):
        text(root)


def test_codes_that_differ_from_the_ntsb_record_stop(tmp_path):
    entries = [entry(k) for k in range(1, 20)]
    root = make_root(tmp_path, entries=entries)
    put_yaml(root, g1.FILE_MAP, {"entries": [entry(k, ntsb_codes=["F:01.05.73"] if k == 5 else ["F:01.05.85"]) for k in range(1, 20)]})
    with pytest.raises(g1.Stop, match="class 5: the name or the ntsb_codes"):
        text(root)


def test_an_issue_map_of_the_wrong_shape_stops(tmp_path):
    root = make_root(tmp_path, entries=[entry(k) for k in range(1, 19)])
    with pytest.raises(g1.Stop, match="right shape"):
        text(root)
    root = make_root(tmp_path / "b", entries=[entry(k, poh_page="") if k == 2 else entry(k) for k in range(1, 20)])
    with pytest.raises(g1.Stop, match="both filled or both empty"):
        text(root)


def test_an_ata_chapter_that_differs_from_the_ntsb_chapter_is_listed(tmp_path):
    entries = [entry(k) for k in range(1, 20)]
    entries[9] = entry(10, ata_chapter="73 Engine Fuel and Control", ntsb_codes=["F:01.05.71.60"])
    entries[11] = entry(12, ata_chapter=None, ntsb_codes=["F:01.05.71.60"], poh_section="", poh_page="")
    entries[12] = entry(13, ntsb_codes=["O:340"])
    entries[13] = entry(14, ntsb_codes=[])
    t = text(make_root(tmp_path, entries=entries))
    assert "| 10 | class 10 | 73 Engine Fuel and Control | F:01.05.71.60 |" in t
    assert t.count("known mismatch") == 1 and "| 12 | class 12 |" not in t.split("known mismatch")[1].split("## 7.")[0]
    t = text(make_root(tmp_path / "b"))
    assert "Every class that has an ATA chapter and a finding code has the same chapter in both." in t


def test_the_ata_and_code_helpers():
    assert g1.ata_number("73 Engine Fuel and Control") == "73" and g1.ata_number(None) is None and g1.ata_number("x") is None
    assert g1.code_chapter("F:01.05.71.60") == "71" and g1.code_chapter("F:01.04.61") == "61" and g1.code_chapter("O:340") is None


def test_no_poh_text_only_section_and_page(tmp_path):
    entries = [entry(k) for k in range(1, 20)]
    t = text(make_root(tmp_path, entries=entries))
    row = [ln for ln in t.splitlines() if ln.startswith("| 1 | class 1 |") and "7-19" in ln][0]
    assert row == "| 1 | class 1 | 85 Reciprocating Engine | 7 | 7-19 | 1 | F:01.05.85 | 101 | yes |"


def test_the_g94_runner_reports_passed_and_failed(tmp_path):
    root = tmp_path / "r"
    (root / "tests").mkdir(parents=True)
    (root / "tests" / "test_p9a_report_fields.py").write_text("def test_a():\n    pass\n\ndef test_b():\n    pass\n", encoding="utf-8")
    assert g1.run_g94(root) == (True, "2 passed")
    (root / "tests" / "test_p9a_report_fields.py").write_text("def test_a():\n    assert False\n", encoding="utf-8")
    ok, msg = g1.run_g94(root)
    assert ok is False and msg.startswith("not passed")


def test_main_writes_the_file_and_check_compares_it(tmp_path, monkeypatch, capsys):
    root = make_root(tmp_path)
    monkeypatch.setattr(g1, "run_g94", lambda r: OK)
    assert g1.main(["--check"], root=root) == 1                       # no file yet
    assert g1.main([], root=root) == 0
    out = root / g1.OUT
    assert out.read_text(encoding="utf-8") == text(root)
    assert g1.main(["--check"], root=root) == 0
    out.write_text(out.read_text(encoding="utf-8") + "x", encoding="utf-8")
    assert g1.main(["--check"], root=root) == 1
    (root / g1.REC_G91).unlink()
    assert g1.main([], root=root) == 1 and "STOP:" in capsys.readouterr().out


def test_a_record_of_the_wrong_shape_is_a_stop_not_a_traceback(tmp_path, monkeypatch, capsys):
    root = make_root(tmp_path)
    monkeypatch.setattr(g1, "run_g94", lambda r: OK)
    p = root / g1.REC_SCORES
    d = json.loads(p.read_text())
    del d["per_fold"][0]["reproduction"]["max_abs_dR"]
    p.write_text(json.dumps(d))
    assert g1.main([], root=root) == 1 and "does not have the shape this script reads" in capsys.readouterr().out
    assert not (root / g1.OUT).exists()
