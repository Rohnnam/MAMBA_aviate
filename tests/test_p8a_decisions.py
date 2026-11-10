"""DEC-59 is in docs/decisions.md once, after DEC-58, and says what the code does."""
import re
from pathlib import Path

from audit import excess_overlap as eo
from audit import p8_constants as pc
from audit import preconditions as pre

ROOT = Path(__file__).resolve().parents[1]


def dec59():
    text = (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8")
    assert len(re.findall(r"^## DEC-59$", text, flags=re.M)) == 1
    assert text.index("## DEC-58") < text.index("## DEC-59")
    return text[text.index("## DEC-59"):]


def test_dec59_names_its_parts():
    d = dec59()
    for key in ("Written before any P8 number exists (R8)", "18 numbered tasks", "11 training runs", "4 control runs", "G8.5", "same group", "predefined fold",
                "no aircraft ID", "P8.17", "DTW_POINTS", "MATCH_KEEP_QUANTILE", "sigma_OAT", "sigma_duration", "Matched-pair BA drop", "OVERLAP_K", "N_PERM_AUDIT",
                "default_rng(0)", "R_eff", "Loudness ratio", "RIDGE_ALPHAS", "leave-one-out", "Integrated gradients", "Midpoint rule", "IG_STEPS", "IG_COMPLETENESS_TOL",
                "FB8.2", "Table P8-A", "12 decimals", "FB8.1", "324", "tie", "F5_OAT_SIGMAS", "F7_CHANNELS", "F7_SIGMA", "median", "phase", "DEC-60",
                "Risks disclosed", "z can be very large", "G8.1 to G8.3", "scripts/calibrate.py", "P8E", "audit/oof.py", "Reproduction gate", "9156 DEV flights",
                "replace=False", "scikit-learn is on the laptop"):
        assert key in d, key


def test_dec59_constants_are_those_of_the_code():
    d = dec59()
    c = pc.constants()
    assert f"DTW_POINTS = {c['DTW_POINTS']}" in d or "DTW_POINTS = 256" in d
    assert c["DTW_POINTS"] == 256 and "(0.5) quantile" in d and c["MATCH_KEEP_QUANTILE"] == 0.5
    assert f"OVERLAP_K ({c['OVERLAP_K']})" in d and f"N_PERM_AUDIT ({c['N_PERM_AUDIT']})" in d
    assert f"IG_STEPS ({c['IG_STEPS']})" in d and f"IG_STEPS_FALLBACK ({c['IG_STEPS_FALLBACK']})" in d and f"IG_COMPLETENESS_TOL ({c['IG_COMPLETENESS_TOL']})" in d
    assert eo.LOGREG_L2 == 1.0 and "0.5 * 1.0 * ||w||^2" in d
    assert len(pre.RIDGE_ALPHAS) == 13 and "logspace(-3, 3, 13)" in d
    assert c["F7_CHANNELS"] == ["E1 CHT1", "E1 OilT", "volt1"] and '"E1 CHT1", "E1 OilT", "volt1"' in d
    assert c["F5_OAT_SIGMAS"] == [0.5, 1.0, 2.0] and "k = 0.5, 1.0, 2.0" in d
    assert len(c["Z_GRID"]) * len(c["REFF_GRID"]) * len(c["LOUD_GRID"]) * len(c["DELTA_GRID"]) * len(c["TAU_GRID"]) == 324


def test_dec59_says_what_it_does_not_claim():
    d = dec59()
    assert "It is not two flights of one aircraft" in d and "changes neither the PLAN nor DEC-45" in d
    assert "they do not show that the audit works on real flights" in d


def test_dec59_oof_tolerances_are_those_of_the_code_and_the_old_claim_is_gone():
    from audit import oof

    d = dec59()
    assert "<= 0.002" in d and oof.REPRO_AUROC_TOL == 0.002 and oof.REPRO_MEAN_DPROB_TOL == 0.002
    assert "<= 0.005" in d and oof.REPRO_BA_TOL == 0.005
    assert "the laptop has no scikit-learn" not in d
