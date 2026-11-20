"""P9B: grounding/conformal.py with hand-checked cases and made-up worlds (no real data)."""
import hashlib
import math

import numpy as np
import pytest

from grounding import conformal as cf


# ---- the quantile
def test_rank_index_hand_checked():
    assert cf.rank_index(9, 0.1) == 9
    assert cf.rank_index(8, 0.1) == 9      # 9 * 0.9 = 8.1 -> 9 > 8
    assert cf.rank_index(99, 0.1) == 90
    assert cf.rank_index(100, 0.1) == 91


def test_qhat_is_the_kth_smallest():
    s = np.array([5, 1, 9, 3, 7, 2, 8, 4, 6.0])      # n = 9, k = 9: the largest
    assert cf.qhat(s, 0.1) == 9.0
    s = np.arange(1, 101, dtype=float)[::-1]          # n = 100, k = 91
    assert cf.qhat(s, 0.1) == 91.0


def test_qhat_is_infinite_when_the_index_is_above_n():
    assert cf.qhat(np.arange(8.0), 0.1) == math.inf
    # and the set is then everything
    sets = cf.lac_sets(cf.binary_probs(np.array([0.5, 0.9])), math.inf)
    assert sets.all()


def test_qhat_does_not_change_its_input_and_rejects_bad_input():
    s = np.array([3.0, 1.0, 2.0] * 10)
    c = s.copy()
    cf.qhat(s, 0.1)
    assert np.array_equal(s, c)
    for bad in (np.array([]), np.array([1.0, np.nan]), np.array([1.0, np.inf])):
        with pytest.raises(ValueError):
            cf.qhat(bad, 0.1)
    for a in (0.0, 1.0, -0.1, 1.5):
        with pytest.raises(ValueError):
            cf.qhat(np.arange(10.0), a)


# ---- the randomization
def test_u_from_key_matches_an_independent_computation():
    for key, seed in ((0, 0), (17, 0), (17, 1), ("abc", 0), (123456, 5)):
        h = hashlib.sha256(f"{seed}:{key}".encode()).digest()
        want = int.from_bytes(h[:8], "big") / 2**64 * 1.0
        got = cf.u_from_key(key, seed)
        assert 0.0 <= got < 1.0
        assert abs(got - want) < 1e-12      # top 53 bits of the first 8 bytes


def test_u_from_key_is_deterministic_and_depends_on_seed_and_key():
    assert cf.u_from_key(5, 0) == cf.u_from_key(5, 0)
    assert cf.u_from_key(5, 0) != cf.u_from_key(5, 1)
    assert cf.u_from_key(5, 0) != cf.u_from_key(6, 0)
    assert np.array_equal(cf.u_from_keys([1, 2, 3], 0), np.array([cf.u_from_key(k, 0) for k in (1, 2, 3)]))


def test_u_from_key_is_roughly_uniform():
    u = cf.u_from_keys(range(20000), 0)
    assert u.min() >= 0.0 and u.max() < 1.0
    assert abs(u.mean() - 0.5) < 0.01
    h, _ = np.histogram(u, bins=10, range=(0, 1))
    assert h.min() > 1700 and h.max() < 2300


# ---- LAC
def test_lac_hand_checked():
    p = cf.binary_probs(np.array([0.8, 0.3, 0.5]))
    assert np.allclose(p, [[0.2, 0.8], [0.7, 0.3], [0.5, 0.5]])
    s = cf.lac_sets(p, 0.25)
    assert s.tolist() == [[False, True], [False, False], [False, False]]      # only 1 - 0.8 = 0.2 is <= 0.25
    s = cf.lac_sets(p, 0.55)
    assert s.tolist() == [[False, True], [True, False], [True, True]]


def test_lac_calibrate_binary_uses_the_true_class_probability():
    p1 = np.array([0.9, 0.2, 0.7, 0.4] * 25)
    y = np.array([1, 0, 0, 1] * 25)
    scores = np.where(y == 1, 1 - p1, p1)
    assert cf.lac_calibrate_binary(p1, y, 0.1) == cf.qhat(scores, 0.1)
    with pytest.raises(ValueError):
        cf.lac_calibrate_binary(p1, np.full(100, 2), 0.1)


# ---- APS
def test_aps_scores_hand_checked():
    p = np.array([[0.5, 0.3, 0.2]])
    assert cf.aps_scores(p, [0], [0.0])[0] == 0.0
    assert cf.aps_scores(p, [1], [0.5])[0] == pytest.approx(0.65)
    assert cf.aps_scores(p, [2], [1.0])[0] == pytest.approx(1.0)       # plain APS: the cumulative sum up to the true class


def test_aps_sets_hand_checked_and_prefix():
    p = np.array([[0.5, 0.3, 0.2]])
    assert cf.aps_sets(p, 0.66, np.array([0.5])).tolist() == [[True, True, False]]
    assert cf.aps_sets(p, 0.0, np.array([0.0])).tolist() == [[True, False, False]]
    assert cf.aps_sets(p, 0.0, np.array([0.5])).tolist() == [[False, False, False]]      # u * pmax = 0.25 > 0: empty set is possible


def test_aps_ties_are_broken_by_class_index():
    p = np.full((1, 4), 0.25)
    # with u = 1 the scores are 0.25, 0.5, 0.75, 1.0 in class order
    assert cf.aps_scores(p, [2], [1.0])[0] == pytest.approx(0.75)
    assert cf.aps_sets(p, 0.5, np.array([1.0])).tolist() == [[True, True, False, False]]


def test_aps_set_is_a_prefix_of_the_ranking_and_agrees_with_the_scores():
    rng = np.random.default_rng(1)
    p = cf.softmax(rng.normal(0, 2, (300, 19)))
    u = rng.random(300)
    q = 0.7
    s = cf.aps_sets(p, q, u)
    order = np.argsort(-p, axis=1, kind="stable")
    ranked = np.take_along_axis(s, order, axis=1)
    for row in ranked:                                  # True, True, ..., False, False
        assert not (row[1:] & ~row[:-1]).any()
    # class c is in the set exactly when its own score (as if it were the true class) is <= q
    for c in range(19):
        sc = cf.aps_scores(p, np.full(300, c), u)
        assert np.array_equal(s[:, c], sc <= q)
    # the set is empty exactly when u * (largest probability) > q
    assert np.array_equal(s.sum(axis=1) == 0, u * p.max(axis=1) > q)


def test_aps_calibrate_uses_the_keys():
    rng = np.random.default_rng(2)
    p = cf.softmax(rng.normal(0, 2, (400, 5)))
    y = rng.integers(0, 5, 400)
    keys = np.arange(400) + 1000
    q = cf.aps_calibrate(p, y, 0.1, keys, 0)
    assert q == cf.qhat(cf.aps_scores(p, y, cf.u_from_keys(keys, 0)), 0.1)
    assert q != cf.aps_calibrate(p, y, 0.1, keys, 1)      # another seed gives other U


# ---- RUL
def test_rul_hand_checked():
    pred = np.array([10.0, 20.0, 30.0, 40.0] * 25)
    y = pred + np.array([1.0, -2.0, 3.0, -4.0] * 25)
    q = cf.rul_calibrate(pred, y, 0.1)
    assert q == 4.0       # k = 91 of 100 sorted |residuals| (25 each of 1, 2, 3, 4) is 4
    lo, hi = cf.rul_interval(np.array([50.0]), q)
    assert (lo[0], hi[0]) == (46.0, 54.0)
    assert cf.interval_coverage(pred, y, 3.0) == 0.75


def test_set_summary_and_coverage():
    sets = np.array([[1, 0, 0], [1, 1, 0], [0, 0, 0], [0, 1, 1]], dtype=bool)
    y = np.array([0, 2, 1, 2])
    assert cf.set_coverage(sets, y) == 0.5
    assert cf.set_covered(sets, y).tolist() == [True, False, False, True]
    r = cf.set_summary(sets, y)
    assert r["coverage"] == 0.5 and r["mean_size"] == 1.25 and r["empty_rate"] == 0.25 and r["single_rate"] == 0.25 and r["n"] == 4


# ---- made-up worlds
def _aps_world(sd, seed, ncal=5000, nte=20000):
    rng = np.random.default_rng(seed)
    n = ncal + nte
    p = cf.softmax(rng.normal(0, sd, (n, 19)))
    y = np.minimum((np.cumsum(p, 1) < rng.random(n)[:, None]).sum(1), 18)
    return p, y, rng.random(n), ncal


def _coverage(p, y, u, ncal, plain):
    uu = np.ones_like(u) if plain else u
    q = cf.qhat(cf.aps_scores(p[:ncal], y[:ncal], uu[:ncal]), 0.1)
    return cf.set_coverage(cf.aps_sets(p[ncal:], q, uu[ncal:]), y[ncal:])


def test_aps_covers_in_an_ordinary_world_both_forms():
    p, y, u, n = _aps_world(2.0, 3)
    assert abs(_coverage(p, y, u, n, plain=False) - 0.9) < 0.01
    assert abs(_coverage(p, y, u, n, plain=True) - 0.9) < 0.01


def test_saturated_probabilities_make_plain_aps_over_cover_and_the_randomized_form_does_not():
    """The reason for the randomization (DEC-69 (a)): demonstration in a made-up world, not a statement about the real head."""
    p, y, u, n = _aps_world(60.0, 3)
    assert (p.max(axis=1) > 0.999).mean() > 0.5
    assert _coverage(p, y, u, n, plain=True) > 0.95
    assert abs(_coverage(p, y, u, n, plain=False) - 0.9) < 0.01


def test_lac_and_rul_cover_in_a_made_up_world():
    rng = np.random.default_rng(4)
    n = 30000
    z = rng.normal(0, 2, n)
    p1 = 1 / (1 + np.exp(-z))
    y = (rng.random(n) < p1).astype(int)
    q = cf.lac_calibrate_binary(p1[:10000], y[:10000], 0.1)
    s = cf.lac_sets(cf.binary_probs(p1[10000:]), q)
    assert abs(cf.set_coverage(s, y[10000:]) - 0.9) < 0.01
    x = rng.random(n)
    yy = 100 * x + rng.normal(0, 1, n) * (5 + 10 * x)
    pred = 100 * x
    q = cf.rul_calibrate(pred[:10000], yy[:10000], 0.1)
    assert abs(cf.interval_coverage(pred[10000:], yy[10000:], q) - 0.9) < 0.01
