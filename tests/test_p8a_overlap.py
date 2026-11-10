"""P8.5, G8.2, G8.3. Excess overlap, R_eff, loudness ratio."""
import numpy as np
import pytest

from audit import excess_overlap as eo
from audit import p8_constants as pc
from audit import preconditions as pre
from audit import p8_synth as sy


def c():
    return pc.constants()


def test_G82_label_in_the_top_direction_gives_z_above_3():
    s, y, _ = sy.states_with_label(direction=0, seed=11)
    r = eo.excess_overlap(s, y, c()["OVERLAP_K"], c()["N_PERM_AUDIT"], seed=0)
    assert r["z"] > 3, r
    assert r["O"] > r["O_null_mean"] + 3 * r["O_null_sd"]


def test_G82_label_orthogonal_to_the_top_3_directions_gives_abs_z_below_2():
    s, y, _ = sy.states_with_label(direction=12, seed=12)
    r = eo.excess_overlap(s, y, c()["OVERLAP_K"], c()["N_PERM_AUDIT"], seed=0)
    assert abs(r["z"]) < 2, r
    assert r["O"] < 0.25


def test_G82_over_20_seeds_the_two_cases_separate():
    """Information as much as a gate: the rate of the two cases over 20 draws of the data (a draw is a different sample)."""
    zs_top, zs_orth = [], []
    for sd in range(20):
        s, y, _ = sy.states_with_label(direction=0, seed=100 + sd)
        zs_top.append(eo.excess_overlap(s, y, 3, 100, seed=sd)["z"])
        s, y, _ = sy.states_with_label(direction=12, seed=200 + sd)
        zs_orth.append(eo.excess_overlap(s, y, 3, 100, seed=sd)["z"])
    assert min(zs_top) > 3
    assert max(abs(v) for v in zs_orth) < 3.5  # a null-like z is about N(0, 1)
    assert np.mean(np.abs(zs_orth)) < 1.5


def test_overlap_is_a_fraction_and_scale_free():
    s, y, _ = sy.states_with_label(direction=1, seed=13)
    a = eo.excess_overlap(s, y, 3, 20, seed=0)
    b = eo.excess_overlap(7.5 * s + 3.0, y, 3, 20, seed=0)  # a shift and a scale of S change nothing
    assert 0.0 <= a["O"] <= 1.0
    assert a["O"] == pytest.approx(b["O"], abs=1e-9) and a["z"] == pytest.approx(b["z"], abs=1e-6)
    assert np.linalg.norm(a["w"]) == pytest.approx(1.0)


def test_overlap_of_known_vectors():
    vk = np.eye(5)[:, :2]
    assert eo.overlap(vk, np.array([1.0, 0, 0, 0, 0])) == pytest.approx(1.0)
    assert eo.overlap(vk, np.array([0, 0, 1.0, 0, 0])) == pytest.approx(0.0)
    assert eo.overlap(vk, np.array([1.0, 1.0, 1.0, 1.0, 0])) == pytest.approx(0.5)
    assert eo.overlap(vk, np.zeros(5)) == 0.0


def test_logistic_regression_matches_a_general_optimizer():
    sp = pytest.importorskip("scipy.optimize")
    rng = np.random.default_rng(3)
    x = rng.normal(size=(150, 6))
    y = (rng.random(150) < 1 / (1 + np.exp(-(x @ np.array([1.0, -1.0, 0.5, 0, 0, 0]) + 0.3)))).astype(float)

    def obj(p):
        z = x @ p[:-1] + p[-1]
        return np.sum(np.logaddexp(0, z) - y * z) + 0.5 * 1.0 * np.sum(p[:-1] ** 2)

    ref = sp.minimize(obj, np.zeros(7), method="BFGS", options={"gtol": 1e-10})
    w, b = eo.fit_logistic(x, y, l2=1.0)
    assert np.allclose(np.r_[w, b], ref.x, atol=1e-4)


def test_logistic_regression_handles_separable_data():
    x = np.r_[np.full((20, 2), 5.0), np.full((20, 2), -5.0)] + np.random.default_rng(0).normal(size=(40, 2)) * 0.1
    y = np.r_[np.ones(20), np.zeros(20)]
    w, b = eo.fit_logistic(x, y)
    assert np.all(np.isfinite(w)) and np.all(w > 0)


def test_permutations_are_reproducible_and_depend_on_the_seed():
    s, y, _ = sy.states_with_label(direction=2, seed=14)
    a = eo.excess_overlap(s, y, 3, 30, seed=5)
    b = eo.excess_overlap(s, y, 3, 30, seed=5)
    d = eo.excess_overlap(s, y, 3, 30, seed=6)
    assert a["z"] == b["z"] and a["O_null_mean"] == b["O_null_mean"]
    assert a["O_null_mean"] != d["O_null_mean"] and a["O"] == d["O"]


def test_both_labels_are_needed():
    s, _, _ = sy.states_with_label(direction=0, n=50, seed=1)
    with pytest.raises(ValueError):
        eo.excess_overlap(s, np.zeros(50), 3, 5)


# ------------------------------------------------------------------------------------------------ R_eff (G8.3)
def test_G83_effective_rank_equals_the_analytic_value():
    eig = np.array([9.0, 4.0, 2.0, 1.0, 0.5, 0.25])
    p = eig / eig.sum()
    want = float(np.exp(-np.sum(p * np.log(p))))
    assert abs(pre.effective_rank_from_eigenvalues(eig) - want) <= 1e-6
    s = sy.exact_covariance_states(eig, n=60, seed=1)
    cov = np.cov(s.T, ddof=0)
    assert np.allclose(np.sort(np.linalg.eigvalsh(cov))[::-1], eig, atol=1e-9)  # the synthetic set has the covariance asked for
    assert abs(pre.effective_rank(s) - want) <= 1e-6


def test_effective_rank_limits():
    assert pre.effective_rank_from_eigenvalues([1, 1, 1, 1]) == pytest.approx(4.0)
    assert pre.effective_rank_from_eigenvalues([5, 0, 0]) == pytest.approx(1.0)
    assert pre.effective_rank_from_eigenvalues([0, 0]) == 0.0
    assert pre.effective_rank_from_eigenvalues([1, 1, -1e-15]) == pytest.approx(2.0)  # rounding below zero is read as 0


# ------------------------------------------------------------------------------------------------ loudness
def test_ridge_map_equals_the_normal_equations_and_the_loo_alpha_equals_brute_force():
    rng = np.random.default_rng(7)
    s = rng.normal(size=(60, 5))
    ss, _ = eo.center_and_scale(s)
    t = rng.normal(size=(60, 2)) + ss[:, :2] @ np.array([[1.0, 0.0], [0.0, 2.0]])
    tz = (t - t.mean(0)) / t.std(0)
    b, a = pre.ridge_map(ss, tz)
    tc = tz - tz.mean(0)
    direct = np.linalg.solve(ss.T @ ss + a * np.eye(5), ss.T @ tc)
    assert np.allclose(b, direct, atol=1e-10)
    # brute-force leave-one-out with an unpenalized intercept
    def loo(alpha):
        err = 0.0
        for i in range(60):
            m = np.ones(60, bool)
            m[i] = False
            xm, tm = ss[m], tz[m]
            mu_x, mu_t = xm.mean(0), tm.mean(0)
            beta = np.linalg.solve((xm - mu_x).T @ (xm - mu_x) + alpha * np.eye(5), (xm - mu_x).T @ (tm - mu_t))
            pred = mu_t + (ss[i] - mu_x) @ beta
            err += float(np.sum((tz[i] - pred) ** 2))
        return err

    errs = [loo(al) for al in pre.RIDGE_ALPHAS]
    assert a == pre.RIDGE_ALPHAS[int(np.argmin(errs))]


def test_op_direction_finds_the_planted_direction_and_loudness_is_a_ratio_of_variances():
    rng = np.random.default_rng(8)
    n, d = 400, 12
    s = rng.normal(size=(n, d)) * np.linspace(2.0, 0.5, d)
    u_true = np.zeros(d)
    u_true[3] = 1.0
    summaries = np.stack([s[:, 3] * 2 + rng.normal(size=n) * 0.1] + [rng.normal(size=n) for _ in range(4)], axis=1)
    u_s, alpha = pre.op_direction(s, summaries)
    assert abs(u_s @ u_true) > 0.95
    u_c = np.zeros(d)
    u_c[0] = 1.0
    ss, _ = eo.center_and_scale(s)
    want = np.var(ss @ u_s) / np.var(ss @ u_c)
    assert pre.loudness_ratio(s, u_s, u_c) == pytest.approx(want)
    assert pre.loudness_ratio(s, u_s, u_s) == pytest.approx(1.0)


def test_preconditions_bundle():
    s, y, _ = sy.states_with_label(direction=0, seed=15)
    r = eo.excess_overlap(s, y, 3, 10, seed=0)
    summ = np.random.default_rng(1).normal(size=(s.shape[0], 5))
    p = pre.preconditions(s, summ, r["w"])
    assert set(p) == {"r_eff", "loudness", "ridge_alpha"} and p["r_eff"] > 1 and np.isfinite(p["loudness"])
