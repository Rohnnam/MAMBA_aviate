"""DEC-65: written before the clean audit runs; says what the code does."""
import json
import re
from pathlib import Path

import numpy as np
import pytest
import yaml

from audit import p8e_au1 as au
from audit import p8e_core as core
from audit import run_clean as rc

ROOT = Path(__file__).resolve().parents[1]


def dec65():
    t = (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8")
    assert t.count("\n## DEC-65\n") + t.startswith("## DEC-65\n") == 1
    i = t.index("## DEC-65\n")
    nxt = re.search(r"^## DEC-\d+\s*$", t[i + 5:], flags=re.M)
    return t[i:] if nxt is None else t[i:i + 5 + nxt.start()]


def test_dec65_is_there_once_and_comes_after_dec64():
    t = (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8")
    heads = re.findall(r"^## (DEC-\d+)\s*$", t, flags=re.M)
    assert heads.count("DEC-65") == 1 and heads.index("DEC-65") == heads.index("DEC-64") + 1


def test_it_was_written_before_any_clean_number_and_changes_nothing_locked():
    t = dec65()
    assert "Written 2026-11-18, before any clean number exists (R8)" in t and "changes neither the PLAN nor DEC-59 to DEC-64" in t
    for k in ("P8.15", "P8.16", "P8.17", "P8.18", "G8.7", "R8.3", "DEC-64 (e)", "D13", "R7", "unlock procedure", "lock-P8b"):
        assert k in t, k


def test_the_thresholds_in_the_text_are_the_locked_ones():
    t = dec65()
    th = yaml.safe_load((ROOT / "configs" / "audit_thresholds.yaml").read_text())
    assert (th["Z_STAR"], th["REFF_STAR"], th["LOUD_STAR"], th["DELTA_STAR"], th["TAU_STAR"]) == (2560, 5, 0.001953125, 0.02, 0.7)
    for k in ("Z_STAR 2560", "REFF_STAR 5", "LOUD_STAR 0.001953125", "DELTA_STAR 0.02", "TAU_STAR 0.7", "MIN_CLASS_FLIGHTS 50", "ATTR_BAND 0.05"):
        assert k in t, k


def test_the_files_commands_and_groupings_in_the_text_are_those_of_the_code():
    t = dec65()
    for f in rc.OUTPUTS + (rc.INPUTS_LIST, "docs/results/P8a_run_binaries.sha256", rc.OOF_JSON, rc.CONTROLS_JSON, rc.B1_MD, "scripts/run_p8e.sh", "docs/results/P8E_checks.json"):
        assert f in t, f
    for cmd in ("python -m audit.run_clean --check-lock", "python -m audit.run_clean --estimate", "python -m audit.run_clean --m-only", "python -m audit.p8_prep dtw --fold k"):
        assert cmd in t, cmd
    assert "overall, by fold, by label (before / after) and by flag (probability >= 0.5 / below)" in t and "These five groupings are fixed" in t and len(core.GROUPINGS) == 4
    assert "pooled over four fold models" in t and "Gauss-Legendre, 64 nodes" in t and "predefined" in t


def test_the_leakage_numbers_in_the_text_are_those_the_code_carries():
    t = dec65()
    assert au.P3_LEAKAGE["A0"] == {"dev": "0.8120", "random": "0.8220", "gap": "+0.0100"} and au.P3_LEAKAGE["InceptionTime"] == {"dev": "0.8067", "random": "0.8200", "gap": "+0.0132"}
    for s in ("A0 +0.0100 (0.8220 minus 0.8120)", "InceptionTime +0.0132", "0.8200 and 0.8067", "R5.3", "DEC-43"):
        assert s in t, s


def test_the_matched_pair_noise_figures_in_the_text_follow_from_the_instances_record():
    t = dec65()
    p = ROOT / "docs" / "results" / "P8_instances.json"
    if not p.is_file():
        pytest.skip("docs/results/P8_instances.json is not in this checkout")
    ins = {i["id"]: i for i in json.loads(p.read_text())["instances"]}
    v = np.array([ins[k]["mp_drop"] for k in ("F5a", "F5b", "F5c", "F7a", "F7b", "F7c")], dtype=float)
    assert round(float(v.mean()), 4) == -0.0054 and round(float(v.std(ddof=1)), 4) == 0.0114 and round(0.02 / float(v.std(ddof=1)), 1) == 1.7
    assert "mean -0.0054, sample sd 0.0114" in t and "about 1.7 of those sd above zero" in t
    assert round(float(ins["F6"]["mp_drop"]), 4) == 0.1335  # F6 changes the profile; it is left out of the six
