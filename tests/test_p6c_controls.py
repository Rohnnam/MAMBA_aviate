"""P6.8. audit.controls: the permutation null."""
import numpy as np
import pytest

from audit.controls import headline, make_permutations, p_value, permutation_test
from audit.probes import Probe

DEV = [2, 5, 10, 16]
UNIT = np.repeat([2, 5, 10, 16, 11, 14], [40, 35, 30, 30, 20, 25])
IS_DEV = np.isin(UNIT, DEV)


def probe_and_y(seed=0, d=6, signal=1.0, m=1):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((len(UNIT), d))
    ys = np.column_stack([signal * x[:, j % d] + rng.standard_normal(len(UNIT)) for j in range(m)])
    p = Probe(x, UNIT, DEV)
    return p, ys[p.dev], ys[~p.dev]


def groups_of(p):
    return {"eval": np.ones(p.n_eval, dtype=bool), "secondary": p.unit_eval == 11}


def test_permutations_stay_inside_each_unit_and_are_permutations():
    ud = UNIT[IS_DEV]
    perms = make_permutations(ud, 50)
    assert perms.shape == (50, len(ud))
    assert np.array_equal(np.sort(perms, axis=1), np.broadcast_to(np.arange(len(ud)), perms.shape))
    assert (ud[perms] == ud[None, :]).all()
    assert not np.array_equal(perms[0], np.arange(len(ud)))  # the permutations are not the identity


def test_permutations_come_from_default_rng_0_one_call_per_unit_in_increasing_order():
    ud = UNIT[IS_DEV]
    perms = make_permutations(ud, 3)
    rng = np.random.default_rng(0)
    for k in range(3):
        for u in (2, 5, 10, 16):
            pos = np.flatnonzero(ud == u)
            assert np.array_equal(perms[k, pos], pos[rng.permutation(len(pos))])
    assert np.array_equal(make_permutations(ud, 3), perms)  # deterministic
    assert make_permutations(ud).shape[0] == 200  # N_PERM


def test_p_value_formula():
    null = np.array([[0.1], [0.2], [0.3], [0.4]])
    assert p_value(np.array([0.25]), null)[0] == pytest.approx((1 + 2) / 5)
    assert p_value(np.array([0.3]), null)[0] == pytest.approx((1 + 2) / 5)  # a tie counts (null >= observed)
    assert p_value(np.array([9.0]), null)[0] == pytest.approx(1 / 5)
    assert p_value(np.array([-9.0]), null)[0] == pytest.approx(1.0)


def test_null_column_layout_equals_one_permutation_at_a_time():
    p, yd, ye = probe_and_y(m=3, signal=0.3)
    perms = make_permutations(p.unit_dev, 7)
    res = permutation_test(p, yd, ye, groups_of(p), perms, max_columns=6)  # 2 permutations per chunk
    for k in range(7):
        pred, _ = p.fit_predict(yd[perms[k]])
        sst = ((ye - ye.mean(axis=0)) ** 2).sum(axis=0)
        r2 = 1 - ((ye - pred) ** 2).sum(axis=0) / sst
        assert np.allclose(res["eval"]["null"][k], r2)
    pred, _ = p.fit_predict(yd)
    assert np.allclose(res["eval"]["r2"], 1 - ((ye - pred) ** 2).sum(axis=0) / ((ye - ye.mean(axis=0)) ** 2).sum(axis=0))


def test_groups_are_scored_on_their_own_rows():
    p, yd, ye = probe_and_y(m=2)
    res = permutation_test(p, yd, ye, groups_of(p), make_permutations(p.unit_dev, 5))
    pred, _ = p.fit_predict(yd)
    m = p.unit_eval == 11
    want = 1 - ((ye[m] - pred[m]) ** 2).sum(axis=0) / ((ye[m] - ye[m].mean(axis=0)) ** 2).sum(axis=0)
    assert np.allclose(res["secondary"]["r2"], want)
    assert not np.allclose(res["secondary"]["r2"], res["eval"]["r2"])


def test_a_real_signal_gets_the_smallest_p_and_pure_noise_does_not():
    p, yd, ye = probe_and_y(signal=2.0)
    res = permutation_test(p, yd, ye, groups_of(p), make_permutations(p.unit_dev, 200))
    assert res["eval"]["p"][0] == pytest.approx(1 / 201)
    assert res["eval"]["r2"][0] > 0.5
    p2, yd2, ye2 = probe_and_y(signal=0.0, seed=3)
    r2 = permutation_test(p2, yd2, ye2, groups_of(p2), make_permutations(p2.unit_dev, 200))
    assert r2["eval"]["p"][0] > 0.01


def test_noise_alarm_rate_is_about_five_percent():
    """Representations of pure noise, 120 targets of noise: about 5 % of the p-values are below 0.05 (a valid permutation test)."""
    rng = np.random.default_rng(11)
    x = rng.standard_normal((len(UNIT), 6))
    p = Probe(x, UNIT, DEV)
    y = rng.standard_normal((len(UNIT), 120))
    res = permutation_test(p, y[p.dev], y[~p.dev], groups_of(p), make_permutations(p.unit_dev, 200))
    rate = float((res["eval"]["p"] < 0.05).mean())
    assert 0.005 <= rate <= 0.13, rate  # 120 trials, expected 6 alarms (5 %); the bounds are about 4 standard deviations


def test_headline_is_the_mean_of_the_columns_under_the_joint_permutation():
    p, yd, ye = probe_and_y(m=3, signal=0.7)
    res = permutation_test(p, yd, ye, groups_of(p), make_permutations(p.unit_dev, 40))
    h, ph = headline(res["eval"], [0, 1, 2])
    assert h == pytest.approx(res["eval"]["r2"].mean())
    null_h = res["eval"]["null"].mean(axis=1)
    assert ph == pytest.approx((1 + (null_h >= h).sum()) / 41)


def test_a_permutation_that_leaves_its_unit_is_refused():
    p, yd, ye = probe_and_y()
    perms = make_permutations(p.unit_dev, 3)
    bad = perms.copy()
    bad[1, 0], bad[1, -1] = bad[1, -1], bad[1, 0]  # swap a row of the first unit with a row of the last unit
    with pytest.raises(AssertionError, match="another unit"):
        permutation_test(p, yd, ye, groups_of(p), bad)
    notperm = perms.copy()
    notperm[0, 1] = notperm[0, 0]
    with pytest.raises(AssertionError, match="not a permutation"):
        permutation_test(p, yd, ye, groups_of(p), notperm)


def test_shapes_are_checked():
    p, yd, ye = probe_and_y()
    perms = make_permutations(p.unit_dev, 3)
    with pytest.raises(ValueError):
        permutation_test(p, yd[:-1], ye, groups_of(p), perms)
    with pytest.raises(ValueError, match="at least 3"):
        permutation_test(p, yd, ye, {"g": np.zeros(p.n_eval, dtype=bool)}, perms)
