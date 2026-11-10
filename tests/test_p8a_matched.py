"""P8.4, G8.1. Matched-profile pairs."""
import numpy as np
import pytest

from audit import matched_pairs as mp
from audit import p8_constants as pc
from audit import p8_synth as sy


def test_batch_dtw_equals_the_double_loop():
    b, a = sy.profiles(5, 4, n=19, seed=1)
    ref = np.array([[mp.dtw_cost(b[i], a[j]) for j in range(4)] for i in range(5)])
    for chunk in (1, 3, 7, 100):
        assert np.allclose(mp.dtw_table(b, a, chunk_pairs=chunk), ref, rtol=0, atol=1e-12)


def test_float32_path_is_close_to_float64():
    b, a = sy.profiles(4, 4, n=40, seed=2)
    t64 = mp.dtw_table(b, a)
    t32 = mp.dtw_table(b, a, dtype=np.float32)
    assert np.allclose(t32, t64, rtol=1e-4, atol=1e-5)


def test_dtw_hand_example():
    a = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    b = np.array([[0.0, 0.0], [2.0, 0.0]])
    # best path: (0,0)->(1,1)? cost |1-2|=1 ... enumerated by hand: a0-b0 0, a1-b0 1, a2-b1 0  => 1
    assert mp.dtw_cost(a, b) == pytest.approx(1.0)
    assert mp.dtw_table(a[None], a[None])[0, 0] == 0.0


def test_dtw_is_symmetric_and_zero_for_equal_profiles():
    b, a = sy.profiles(3, 3, n=25, seed=3)
    t = mp.dtw_table(b, a)
    tt = mp.dtw_table(a, b)
    assert np.allclose(t, tt.T, atol=1e-12)
    assert np.all(np.diag(mp.dtw_table(b, b)) == 0.0)


def test_G81_identical_profiles_give_D_zero_and_the_minimum_pair_is_selected():
    """G8.1. Five after-flights; before-flight i has an identical after-flight (same profile, OAT, duration) at column perm[i]."""
    c = pc.constants()
    n = 32
    b, _ = sy.profiles(5, 5, n=n, seed=4)
    perm = np.array([3, 0, 4, 1, 2])
    a = np.empty_like(b)
    a[perm] = b  # after-flight perm[i] is a copy of before-flight i
    oat_b = np.array([10.0, 12.0, 14.0, 16.0, 18.0])
    oat_a = np.empty(5)
    oat_a[perm] = oat_b
    dur_b = np.array([3000.0, 3500.0, 4000.0, 4500.0, 5000.0])
    dur_a = np.empty(5)
    dur_a[perm] = dur_b
    dtw = mp.dtw_table(b, a)
    dist = mp.combine(dtw, oat_b, oat_a, dur_b, dur_a, sigma_oat=5.0, sigma_dur=1000.0, n_points=n)
    assert np.all(dist[np.arange(5), perm] == 0.0)  # identical profiles: D = 0
    sel = mp.select_pairs(dist, c["MATCH_KEEP_QUANTILE"])
    assert np.array_equal(sel["j"], perm)  # the pair with the minimum D is the identical one
    assert np.all(sel["dmin"] == 0.0) and sel["keep"].all()


def test_combine_formula():
    dtw = np.array([[256.0, 512.0]])
    d = mp.combine(dtw, [10.0], [12.0, 9.0], [1000.0], [1500.0, 500.0], sigma_oat=2.0, sigma_dur=500.0, n_points=256)
    assert d[0, 0] == pytest.approx(1.0 + 1.0 + 1.0)
    assert d[0, 1] == pytest.approx(2.0 + 0.5 + 1.0)


def test_select_pairs_quantile_ties_and_nan():
    dist = np.array([[3.0, 1.0, 1.0], [0.5, 9.0, 9.0], [2.0, 4.0, 8.0], [7.0, 6.0, 5.0]])
    sel = mp.select_pairs(dist, 0.5)
    assert list(sel["j"]) == [1, 0, 0, 2]  # first on a tie
    assert list(sel["dmin"]) == [1.0, 0.5, 2.0, 5.0]
    assert sel["threshold"] == pytest.approx(np.quantile([1.0, 0.5, 2.0, 5.0], 0.5))
    assert list(sel["keep"]) == [True, True, False, False]
    rows, cols = mp.matched_flights(sel)
    assert list(rows) == [0, 1] and list(cols) == [0, 1]
    dist2 = dist.copy()
    dist2[2, :] = np.nan
    s2 = mp.select_pairs(dist2, 0.5)
    assert not s2["keep"][2] and np.isinf(s2["dmin"][2])


def test_an_after_flight_can_match_more_than_one_before_flight_and_is_counted_once():
    dist = np.array([[0.1, 5.0], [0.2, 5.0], [0.3, 5.0]])
    sel = mp.select_pairs(dist, 1.0)
    rows, cols = mp.matched_flights(sel)
    assert list(rows) == [0, 1, 2] and list(cols) == [0]


def test_resample_profile_fill_and_zscore():
    alt = np.array([np.nan, 100.0, np.nan, 300.0, 400.0])
    ias = np.array([50.0, 60.0, 70.0, np.nan, np.nan])
    p = mp.resample_profile(alt, ias, 5, alt_mean=0.0, alt_std=100.0, ias_mean=50.0, ias_std=10.0)
    # forward fill: alt = [100, 100, 100, 300, 400]; ias = [50, 60, 70, 70, 70]
    assert np.allclose(p[:, 0], [1, 1, 1, 3, 4]) and np.allclose(p[:, 1], [0, 1, 2, 2, 2])
    assert mp.resample_profile(np.full(5, np.nan), ias, 5, 0, 1, 0, 1) is None
    p3 = mp.resample_profile(alt, ias, 9, 0.0, 100.0, 50.0, 10.0)
    assert p3.shape == (9, 2) and p3[0, 0] == pytest.approx(1.0) and p3[-1, 0] == pytest.approx(4.0)


def test_resample_profile_is_independent_of_the_length_in_the_sense_of_the_shape():
    t = np.linspace(0, 1, 100)
    p100 = mp.resample_profile(1000 * t, 100 + 0 * t, 16, 0, 1, 0, 1)
    t2 = np.linspace(0, 1, 777)
    p777 = mp.resample_profile(1000 * t2, 100 + 0 * t2, 16, 0, 1, 0, 1)
    assert np.allclose(p100, p777, atol=1e-9)  # the same shape at another sampling gives the same 16 points


def test_the_cached_dtw_serves_a_changed_oat():
    """F5: OAT of the before-flights is moved. The DTW table is the same; the selection can change."""
    n = 16
    b, a = sy.profiles(3, 3, n=n, seed=5)
    dtw = mp.dtw_table(b, a)
    oat_b = np.array([10.0, 10.0, 10.0])
    oat_a = np.array([10.0, 10.0, 10.0])
    dur = np.array([1000.0] * 3)
    d0 = mp.combine(dtw, oat_b, oat_a, dur, dur, 5.0, 1000.0, n)
    d1 = mp.combine(dtw, oat_b + 5.0 * np.array([0, 0, 1.0]), oat_a, dur, dur, 5.0, 1000.0, n)
    assert np.allclose(d0[:2], d1[:2]) and np.allclose(d1[2], d0[2] + 1.0)
