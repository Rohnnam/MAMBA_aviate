"""DEC-63: written before the calibration is run; says what the code does."""
import re
from pathlib import Path

import yaml

from audit import p8_constants as pc

ROOT = Path(__file__).resolve().parents[1]


def dec63():
    t = (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8")
    assert t.count("\n## DEC-63\n") + t.startswith("## DEC-63\n") == 1
    i = t.index("## DEC-63\n")
    nxt = re.search(r"^## DEC-\d+\s*$", t[i + 5:], flags=re.M)  # cut at the next record: DEC-64 and later are not part of DEC-63 (lock-P8a, DEC-64)
    return t[i:] if nxt is None else t[i:i + 5 + nxt.start()]


def test_dec63_is_there_once_and_comes_after_dec62():
    t = (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8")
    heads = re.findall(r"^## (DEC-\d+)\s*$", t, flags=re.M)
    assert heads.count("DEC-63") == 1 and heads.index("DEC-63") == heads.index("DEC-62") + 1
    assert dec63().startswith("## DEC-63\n") and "## DEC-64" not in dec63()


def test_it_was_written_before_any_calibration_and_names_the_user_decision():
    t = dec63()
    assert "Written before any calibration was run" in t and "No file docs/results/P8_calibration*.json or configs/audit_thresholds.yaml exists when this is written" in t
    assert "As written, then widen grids, both on record (Recommended)" in t and "2026-11-18" in t and "DEC-60" in t and "76cd342" in t


def test_it_states_the_commands_and_the_files_the_code_uses():
    t = dec63()
    assert "python scripts/calibrate.py --out docs/results/P8_thresholds_aswritten.yaml --record docs/results/P8_calibration_aswritten.json" in t
    assert "python scripts/calibrate.py --grids configs/p8_grids_widened.yaml" in t and "--check" in t
    for f in ("configs/audit_thresholds.yaml", "configs/p8_grids_widened.yaml", "docs/results/P8_calibration.json", "docs/results/P8_calibration_aswritten.json", "docs/results/P8_thresholds_aswritten.yaml",
              "docs/results/R8_1.json", "docs/results/R8_1.md", "docs/results/P8a_weights.sha256", "scripts/run_p8d.sh"):
        assert f in t, f
    assert "D13" in t and "R7" in t and "FB8.1" in t


def test_the_grid_rule_in_the_text_is_the_rule_of_the_file():
    t = dec63()
    g = yaml.safe_load((ROOT / "configs" / "p8_grids_widened.yaml").read_text())
    c = pc.constants()
    assert "5616" in t and "324" in t and len(g["Z_GRID"]) * len(g["LOUD_GRID"]) * len(c["REFF_GRID"]) * len(c["DELTA_GRID"]) * len(c["TAU_GRID"]) == 5616
    assert "2560" in t and "0.001953125" in t  # the ends of the two widened grids
    assert str(g["Z_GRID"][-1]) in t and str(g["LOUD_GRID"][0]) in t
    for k in ("REFF_GRID", "DELTA_GRID", "TAU_GRID"):
        assert g.get(k) is None  # these three grids are those of the PLAN
    assert "REFF_GRID" in t and "DELTA_GRID" in t and "TAU_GRID" in t
    assert "5 * 2^j for j = 0 to 9" in t and "0.5 * 2^-j for j = 8 down to 0" in t  # the rule of the two grids
