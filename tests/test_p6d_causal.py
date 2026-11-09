"""P6.11, P6.12. The numpy parts of audit.causal and audit.variance: the steering vector, the slope and monotonic shares, the plan reader, the variance
decomposition, and the record text. No torch, no repository module."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pytest

from audit import causal, variance

ALPHAS = [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0]


# ---------------------------------------------------------------------------------------------------- steering vector
def test_steering_vector_is_alpha_sigma_u_times_the_dev_std():
    u = np.array([0.6, 0.0, 0.8])
    std = np.array([2.0, 5.0, 0.5])
    v = causal.steering_vector(1.5, 3.0, u, std)
    assert np.allclose(v, 1.5 * 3.0 * u * std)
    assert np.allclose(causal.steering_vector(0.0, 3.0, u, std), 0)
    assert np.allclose(causal.steering_vector(-2.0, 3.0, u, std), -2 * causal.steering_vector(1.0, 3.0, u, std))


def test_steering_in_the_standardized_space_has_length_alpha_sigma():
    rng = np.random.default_rng(0)
    u = rng.standard_normal(64)
    u /= np.linalg.norm(u)
    std = rng.uniform(0.2, 4.0, 64)
    v = causal.steering_vector(2.0, 1.7, u, std)
    assert np.linalg.norm(v / std) == pytest.approx(2.0 * 1.7)  # back in the standardized space the shift is alpha * sigma along u


# ---------------------------------------------------------------------------------------------------- summarize
def _preds(slopes, flat=()):
    a = np.array(ALPHAS)
    p = 50.0 + np.outer(a, np.asarray(slopes, dtype=np.float64))
    for c in flat:
        p[:, c] = 50.0
    return p


def test_summary_of_linear_responses():
    p = _preds([-3.0, -3.0, -3.0, 2.0])
    s = causal.summarize(ALPHAS, p, expected_sign=-1)
    assert s["slope_mean"] == pytest.approx((-9 + 2) / 4) and s["slope_median"] == pytest.approx(-3.0)
    assert s["monotonic_expected"] == pytest.approx(0.75) and s["monotonic_opposite"] == pytest.approx(0.25)
    assert s["share_slope_expected_sign"] == pytest.approx(0.75)
    assert s["mean_rul_by_alpha"] == pytest.approx(p.mean(axis=1).tolist())


def test_the_expected_sign_decides_which_share_is_which():
    p = _preds([1.0, 1.0, -1.0])
    a, b = causal.summarize(ALPHAS, p, +1), causal.summarize(ALPHAS, p, -1)
    assert (a["monotonic_expected"], a["monotonic_opposite"]) == pytest.approx((2 / 3, 1 / 3))
    assert (b["monotonic_expected"], b["monotonic_opposite"]) == pytest.approx((1 / 3, 2 / 3))


def test_a_flat_response_is_not_monotonic_in_either_direction():
    s = causal.summarize(ALPHAS, _preds([1.0, 1.0], flat=[1]), +1)
    assert s["monotonic_expected"] == pytest.approx(0.5) and s["monotonic_opposite"] == 0.0


def test_a_response_with_one_wrong_step_is_not_monotonic():
    p = _preds([2.0, 2.0])
    p[3, 1] = p[2, 1] - 0.1  # one step goes the other way
    s = causal.summarize(ALPHAS, p, +1)
    assert s["monotonic_expected"] == pytest.approx(0.5)
    assert s["share_slope_expected_sign"] == 1.0  # the least-squares slope still has the expected sign


def test_the_slope_is_the_least_squares_slope():
    rng = np.random.default_rng(3)
    p = rng.standard_normal((7, 20)) * 5 + 30
    s = causal.summarize(ALPHAS, p, +1)
    want = np.array([np.polyfit(ALPHAS, p[:, c], 1)[0] for c in range(20)])
    assert s["slope_mean"] == pytest.approx(want.mean()) and s["slope_median"] == pytest.approx(np.median(want))


def test_summary_by_unit():
    p = _preds([1.0, 1.0, -1.0, -1.0, -1.0])
    s = causal.summarize(ALPHAS, p, +1, unit=np.array([11, 11, 14, 14, 15]))
    assert set(s["by_unit"]) == {11, 14, 15}
    assert s["by_unit"][11]["monotonic_expected"] == 1.0 and s["by_unit"][14]["monotonic_expected"] == 0.0 and s["by_unit"][14]["monotonic_opposite"] == 1.0
    assert s["by_unit"][14]["n_cycles"] == 2 and s["by_unit"][15]["n_cycles"] == 1


@pytest.mark.parametrize("alphas,preds,sign", [
    ([1.0, 0.0, 2.0], np.zeros((3, 2)), 1),  # not increasing
    ([0.0, 1.0], np.zeros((3, 2)), 1),  # wrong number of alphas
    ([0.0, 1.0], np.array([[0.0, np.nan], [1.0, 1.0]]), 1),  # not finite
    ([0.0, 1.0], np.zeros((2, 2)), 0),  # no sign
])  # fmt: skip
def test_summary_refuses_bad_input(alphas, preds, sign):
    with pytest.raises(ValueError):
        causal.summarize(alphas, preds, sign)


# ---------------------------------------------------------------------------------------------------- the plan
def good_plan():
    u = np.zeros(8)
    u[0] = 1.0
    comp = {"component": "HPT_eff_mod", "block": "h2", "r2_theta_tilde_by_block": {"h1": 0.1, "h2": 0.3, "h3": 0.2}, "highest_r2_is_negative": False,
            "ridge_alpha": 1.0, "u": u.tolist(), "dev_mean": [0.0] * 8, "dev_std": [1.0] * 8, "sigma": 0.5, "corr_theta_y_dev": -0.4, "expected_sign": -1}  # fmt: skip
    return {"model_id": causal.MODEL_ID, "rep_sha256": "ab" * 32, "alphas": ALPHAS, "components": [comp]}


def write_plan(tmp_path, plan):
    p = tmp_path / "plan.json"
    p.write_text(json.dumps(plan), encoding="utf-8")
    return p


def test_load_plan_accepts_a_good_plan(tmp_path):
    plan = causal.load_plan(write_plan(tmp_path, good_plan()))
    assert plan["alphas"] == ALPHAS and plan["components"][0]["block"] == "h2"


def test_load_plan_stops_on_a_missing_file(tmp_path):
    with pytest.raises(causal.Stop, match="is missing"):
        causal.load_plan(tmp_path / "nope.json")


@pytest.mark.parametrize("mutate,match", [
    (lambda p: p.update(model_id="A0N_ds02_s0"), "not the causal plan"),
    (lambda p: p["components"][0].update(u=[0.5] * 8), "unit direction"),
    (lambda p: p["components"][0].update(sigma=0.0), "unit direction"),
    (lambda p: p["components"][0].update(expected_sign=0), "unit direction"),
    (lambda p: p["components"][0].update(dev_std=[1.0] * 7), "unit direction"),
    (lambda p: p["components"][0].update(block="h4"), "non-final"),
    (lambda p: p.update(alphas=[-1.0, 1.0]), "contain 0"),
    (lambda p: p.update(alphas=[0.0, -1.0, 1.0]), "increasing"),
    (lambda p: p.update(components=[]), "not the causal plan"),
])  # fmt: skip
def test_load_plan_stops_on_a_bad_plan(tmp_path, mutate, match):
    plan = good_plan()
    mutate(plan)
    with pytest.raises(causal.Stop, match=match):
        causal.load_plan(write_plan(tmp_path, plan))


def test_numpy_parts_import_without_torch():
    import subprocess

    code = "import sys; import audit.causal, audit.variance; assert 'torch' not in sys.modules; assert 'data.ncmapss_analysis' not in sys.modules"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=Path(__file__).resolve().parents[1])
    assert r.returncode == 0, r.stderr


def test_pb2_markdown():
    comp = good_plan()["components"][0]
    comp["summary"] = causal.summarize(ALPHAS, _preds([-3.0, -3.0, 2.0]), -1, unit=np.array([11, 14, 14]))
    comp["highest_r2_is_negative"] = True
    info = {"model_id": causal.MODEL_ID, "best_pt_sha256": "cd" * 32, "backend": "fused", "alphas": ALPHAS, "n_eval": 3, "base_check_max_abs": 1e-6, "components": [comp]}
    md = causal.pb2_markdown(info)
    for needle in ("PB2: causal check (R6.2)", "HPT_eff_mod", "(highest is negative)", "| 11 |", "| 14 |", "Monotonic, expected sign", "-2, -1, -0.5, 0, 0.5, 1, 2", "reproduces the RUL of the extraction"):
        assert needle in md, needle


# ---------------------------------------------------------------------------------------------------- variance
def brute_force(flights):
    """flights: list of (n_c, d) arrays of steps. Total variance of all steps, within and between, by definition."""
    allx = np.concatenate(flights)
    total = allx.var(axis=0).sum()
    within = sum(((f - f.mean(axis=0)) ** 2).sum() for f in flights) / len(allx)
    between = sum(len(f) * ((f.mean(axis=0) - allx.mean(axis=0)) ** 2).sum() for f in flights) / len(allx)
    return total, within, between


def make_flights(seed=0, n=12, d=5):
    rng = np.random.default_rng(seed)
    return [rng.standard_normal((int(rng.integers(3, 40)), d)) * rng.uniform(0.5, 2.0) + rng.standard_normal(d) * 3 for _ in range(n)]


def test_decompose_equals_the_definition():
    fl = make_flights()
    dec = variance.decompose([len(f) for f in fl], np.stack([f.mean(axis=0) for f in fl]), np.stack([f.var(axis=0) for f in fl]))
    total, within, between = brute_force(fl)
    assert dec["total_sum"] == pytest.approx(total) and dec["within_sum"] == pytest.approx(within) and dec["between_sum"] == pytest.approx(between)
    assert dec["within_fraction"] + dec["between_fraction"] == pytest.approx(1.0)
    assert dec["within_sum"] + dec["between_sum"] == pytest.approx(dec["total_sum"])
    assert dec["n_flights"] == 12 and dec["n_steps"] == sum(len(f) for f in fl) and dec["d"] == 5


def test_all_variance_is_between_when_each_flight_is_constant():
    fl = [np.full((n, 3), v) for n, v in ((5, 1.0), (9, 4.0), (2, -2.0))]
    dec = variance.decompose([5, 9, 2], np.stack([f[0] for f in fl]), np.zeros((3, 3)))
    assert dec["within_fraction"] == 0.0 and dec["between_fraction"] == pytest.approx(1.0)


def test_all_variance_is_within_when_every_flight_has_the_same_mean():
    rng = np.random.default_rng(1)
    fl = [rng.standard_normal((n, 4)) for n in (50, 70, 30)]
    fl = [f - f.mean(axis=0) for f in fl]
    dec = variance.decompose([len(f) for f in fl], np.zeros((3, 4)), np.stack([f.var(axis=0) for f in fl]))
    assert dec["between_fraction"] == pytest.approx(0.0, abs=1e-12) and dec["within_fraction"] == pytest.approx(1.0)


def test_a_longer_flight_weighs_more():
    means = np.array([[0.0], [10.0]])
    a = variance.decompose([1, 99], means, np.zeros((2, 1)))["total_sum"]
    b = variance.decompose([50, 50], means, np.zeros((2, 1)))["total_sum"]
    assert a == pytest.approx(0.99 * 0.01 * 100) and b == pytest.approx(25.0)


def test_decompose_refuses_bad_input():
    with pytest.raises(ValueError):
        variance.decompose([0, 3], np.zeros((2, 2)), np.zeros((2, 2)))
    with pytest.raises(ValueError):
        variance.decompose([3, 3], np.zeros((2, 2)), np.zeros((3, 2)))
    with pytest.raises(ValueError, match="zero"):
        variance.decompose([3, 3], np.zeros((2, 2)), np.zeros((2, 2)))


def test_pb3_markdown():
    fl = make_flights()
    dec = variance.decompose([len(f) for f in fl], np.stack([f.mean(axis=0) for f in fl]), np.stack([f.var(axis=0) for f in fl]))
    info = {"model_id": variance.MODEL_ID, "mean_check_max_abs": 1e-7, "mean_check_scale": 3.0, "all": dec, "by_unit": {11: dec, 14: dec}}
    md = variance.pb3_markdown(info)
    for needle in ("PB3: within-flight and between-flight variance (R6.3)", "all EVAL flights", "| unit 11 |", "| unit 14 |", "Within-flight fraction", "pooled h4"):
        assert needle in md, needle
