"""P7.7, P7.8, DEC-55 b. CR, CE, the undefined rule, the difference in R2, the constants."""
import pytest

from audit import erasure


def test_headline_is_the_mean():
    assert erasure.headline_mean([0.9, 0.3, -0.3]) == pytest.approx(0.3)
    with pytest.raises(ValueError):
        erasure.headline_mean([])
    with pytest.raises(ValueError):
        erasure.headline_mean([0.1, float("nan")])


def test_cr_formula_and_cases():
    assert erasure.context_removal(0.7, 0.35)["value"] == pytest.approx(0.5)
    assert erasure.context_removal(0.7, 0.0)["value"] == pytest.approx(1.0)
    assert erasure.context_removal(0.7, -0.7)["value"] == pytest.approx(2.0)  # R2 has no lower bound, so CR can pass 1
    assert erasure.context_removal(0.7, 0.9)["value"] == pytest.approx(-0.2857142857)
    u = erasure.context_removal(-0.1, 0.2)
    assert u["value"] is None and u["status"] == "undefined" and "<= 0" in u["reason"]
    assert erasure.context_removal(0.0, 0.2)["status"] == "undefined"


def test_ce_formula_when_defined():
    r = erasure.collateral_erasure(0.4, 0.1, 0.01)
    assert r["status"] == "defined" and r["value"] == pytest.approx(0.75)
    assert erasure.collateral_erasure(0.4, 0.4, 0.01)["value"] == pytest.approx(0.0)


def test_ce_is_undefined_when_the_p_value_is_not_below_p_sig():
    r = erasure.collateral_erasure(0.4, 0.1, 0.05)
    assert r["value"] is None and "P_SIG" in r["reason"]
    assert erasure.collateral_erasure(0.4, 0.1, 0.049)["status"] == "defined"


def test_ce_is_undefined_when_r2_before_is_not_positive_even_with_a_small_p():
    """The user's decision of 2026-11-09 (DEC-55 b): the F*-N seed 0 headline is -0.283 with p 0.005."""
    r = erasure.collateral_erasure(-0.283, -0.5, 0.005)
    assert r["value"] is None and r["status"] == "undefined" and "<= 0" in r["reason"]
    assert erasure.collateral_erasure(0.0, 0.1, 0.005)["status"] == "undefined"


def test_ce_names_both_reasons_when_both_apply():
    r = erasure.collateral_erasure(-0.2, 0.0, 0.5)
    assert "P_SIG" in r["reason"] and "<= 0" in r["reason"]


def test_delta_r2_is_defined_for_every_sign():
    assert erasure.delta_r2(-0.5, -0.283) == pytest.approx(-0.217)
    assert erasure.delta_r2(0.2, 0.4) == pytest.approx(-0.2)


def test_constants_are_the_plan_values():
    c = erasure.constants()
    assert c["GRL_LAMBDAS"] == [0.01, 0.1, 0.3, 1.0, 3.0] and c["F4_LAMBDA"] == 10.0 and c["REGIME_KMEANS"] == 6
    assert c["P_SIG"] == 0.05 and len(c["W_SUMMARIES"]) == 6


def test_constants_stop_when_the_yaml_differs_from_the_plan(tmp_path):
    text = (erasure.ROOT / "configs" / "plan_constants.yaml").read_text(encoding="utf-8").replace("F4_LAMBDA: 10", "F4_LAMBDA: 5")
    p = tmp_path / "c.yaml"
    p.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="F4_LAMBDA"):
        erasure.constants(p)


def test_lam_text():
    assert [erasure.lam_text(v) for v in (0.01, 0.1, 0.3, 1, 3.0, 10)] == ["0.01", "0.1", "0.3", "1", "3", "10"]
