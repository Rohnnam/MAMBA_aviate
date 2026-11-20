"""DEC-69: written before any conformal number exists on real data; says what the code of P9B does and agrees with its constants."""
import re
from pathlib import Path

from grounding import g91, issue_scores

ROOT = Path(__file__).resolve().parents[1]


def dec69():
    t = (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8")
    assert t.count("\n## DEC-69\n") + t.startswith("## DEC-69\n") == 1
    i = t.index("## DEC-69\n")
    j = t.find("\n## DEC-", i + 5)
    return t[i:j + 1 if j >= 0 else len(t)]


def test_dec69_is_there_once_and_comes_right_after_dec68():
    t = (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8")
    heads = re.findall(r"^## (DEC-\d+)\s*$", t, flags=re.M)
    assert heads.count("DEC-69") == 1 and heads[heads.index("DEC-69") - 1] == "DEC-68"
    assert dec69().startswith("## DEC-69\n")


def test_it_says_that_no_real_conformal_number_existed_and_what_was_tried():
    t = dec69()
    assert "Written 2026-11-20" in t and "before any conformal number exists on real data" in t
    assert "20 to 200 trials" in t and "were not changed after that" in t and "aps_mismatch" in t


def test_the_gate_design_in_the_text_is_the_design_in_the_code():
    t = dec69()
    assert f"[{g91.WINDOW[0]}, {g91.WINDOW[1]}]" in t and "1,000 trials" in t and g91.N_TRIALS == 1000
    assert f"n_cal = {g91.N_CAL}" in t and f"n_test = {g91.N_TEST}" in t and f"alpha = {g91.ALPHA}" in t and f"K = {g91.K}" in t
    assert "T = 1, 0.5 and 2" in t and "b = 0 and 5" in t and "N(0, 2^2)" in t and "(5 + 10 x)^2" in t
    assert "alpha / 2" in t and "half the quantile" in t and "R11" in t and "FIX_ATTEMPTS_MAX" in t
    assert "numpy.random.default_rng([0, t, c])" in t


def test_the_extraction_tolerances_in_the_text_are_those_of_the_code():
    t = dec69()
    assert "at most 1e-3" in t and issue_scores.TOL_LOGIT == 1e-3 and issue_scores.TOL_R == 1e-3
    assert "runs/P9_issue/F_dev<k>.npz" in t and "docs/results/P9_issue_scores.sha256" in t


def test_it_states_the_limits_and_the_open_choices():
    t = dec69()
    for s in ("R14", "R15", "P11.1", "exchangeab", "u_from_key", "P10.8", "binary_flag.value", "leave-one-fold-out", "RECORD", "the user may drop",
              "the user should verify the reference", "randomized", "Claude has not seen the real issue head's outputs", "grounding/calibration.json"):
        assert s in t, s
    assert "(g) README carry-forwards" in t and "(f) What was not tested" in t


def test_it_does_not_claim_that_plain_aps_over_covers_in_general():
    t = dec69()
    assert "when many probabilities are saturated" in t and "In a made-up world with ordinary probabilities the two forms were the same" in t
