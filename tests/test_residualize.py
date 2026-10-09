"""G1.6 and unit tests for audit/residualize.py (P1.14).

G1.6: for synthetic theta = f(c) + g(Fc) + h(W) + noise, Var(theta_tilde) / Var(noise) is in [0.9, 1.1].
The nuisance functions are fixed here, before any result: f saturating in c, g one offset per flight class,
h linear in the W summaries (the residualizer is linear in W).
"""

import numpy as np
import pytest

from audit import residualize as rz
from audit.residualize import Residualizer, natural_spline_basis, variance_ratio

N_W = len(rz.W_SUMMARIES)


def make_cycles(n_units=8, n_cycles=80, seed=0):
    """Cycles of n_units units. Fc and W are correlated with each other and with the unit."""
    rng = np.random.default_rng(seed)
    unit = np.repeat(np.arange(n_units), n_cycles)
    c = np.tile(np.arange(1, n_cycles + 1), n_units).astype(float)
    fc = rng.integers(1, 4, size=unit.size)
    w = rng.normal(size=(unit.size, N_W)) + 0.8 * fc[:, None] + 0.02 * c[:, None]
    return unit, c, fc, w


def nuisance(c, fc, w):
    f = 4.0 * (1.0 - np.exp(-c / 40.0))
    g = np.select([fc == 1, fc == 2, fc == 3], [0.0, 0.7, -0.5])
    h = w @ np.array([0.5, -0.3, 0.2, 0.0, 0.4, -0.2])
    return f + g + h


def synth(seed, noise_sd=0.3, **kw):
    unit, c, fc, w = make_cycles(seed=seed, **kw)
    noise = np.random.default_rng(seed + 1000).normal(scale=noise_sd, size=c.size)
    return unit, c, fc, w, nuisance(c, fc, w) + noise, noise


# ------------------------------------------------------------------ G1.6


@pytest.mark.parametrize("seed", range(5))
def test_g16_residual_variance_equals_noise_variance(seed):
    unit, c, fc, w, theta, noise = synth(seed)
    r = Residualizer().fit(theta, c, fc, w, unit, allowed_units=set(unit))
    tilde = r.residual(theta, c, fc, w)
    ratio = tilde.var() / noise.var()
    assert 0.9 <= ratio <= 1.1, ratio


def test_g16_with_more_cycles_per_unit():
    """250 cycles per unit. f is sharply curved at small c, so a 5-knot spline leaves a small misfit."""
    for seed in range(3):
        unit, c, fc, w, theta, noise = synth(seed, n_units=20, n_cycles=250)
        r = Residualizer().fit(theta, c, fc, w, unit, set(unit))
        ratio = r.residual(theta, c, fc, w).var() / noise.var()
        assert 0.9 <= ratio <= 1.1, ratio


def test_ratio_is_one_when_the_nuisance_is_inside_the_model_class():
    """Large sample, f inside the span of the spline basis: no approximation error, so the ratio tends to 1."""
    unit, c, fc, w = make_cycles(n_units=40, n_cycles=250, seed=7)
    knots = np.quantile(c, np.linspace(0, 1, rz.SPLINE_KNOTS))
    f = natural_spline_basis(c, knots) @ np.array([1.0, -2.0, 1.5, 0.7])
    g = np.select([fc == 1, fc == 2, fc == 3], [0.0, 0.7, -0.5])
    noise = np.random.default_rng(8).normal(scale=0.3, size=c.size)
    theta = f + g + w @ np.array([0.5, -0.3, 0.2, 0.0, 0.4, -0.2]) + noise
    r = Residualizer().fit(theta, c, fc, w, unit, set(unit))
    ratio = r.residual(theta, c, fc, w).var() / noise.var()
    assert 0.99 <= ratio <= 1.01, ratio


# ------------------------------------------------------------------ the fit itself


def test_no_noise_gives_zero_residual_for_a_spline_in_c():
    unit, c, fc, w = make_cycles()
    # in the span of the model: a cubic that the natural basis reproduces inside the knots is not exact,
    # so use a function inside the span: a linear term, a basis column, offsets, and a linear term in W
    knots = np.quantile(c, np.linspace(0, 1, rz.SPLINE_KNOTS))
    basis = natural_spline_basis(c, knots)
    theta = 2.0 * c + 3.0 * basis[:, 2] + np.where(fc == 2, 1.5, 0.0) + w @ np.arange(1, N_W + 1)
    r = Residualizer().fit(theta, c, fc, w, unit, set(unit))
    assert np.abs(r.residual(theta, c, fc, w)).max() < 1e-8


def test_residual_is_orthogonal_to_the_design_columns():
    unit, c, fc, w, theta, _ = synth(3)
    r = Residualizer().fit(theta, c, fc, w, unit, set(unit))
    tilde = r.residual(theta, c, fc, w)
    design = r._design(c, fc, w)
    assert np.abs(design.T @ tilde).max() < 1e-8 * np.abs(design).max() * c.size
    assert abs(np.corrcoef(tilde, c)[0, 1]) < 1e-10


def test_the_health_signal_survives():
    """theta = nuisance + s, with s independent of c, Fc, W: theta_tilde must track s."""
    unit, c, fc, w = make_cycles(n_units=10, n_cycles=100, seed=11)
    s = np.random.default_rng(5).normal(size=c.size)
    theta = nuisance(c, fc, w) + s
    r = Residualizer().fit(theta, c, fc, w, unit, set(unit))
    tilde = r.residual(theta, c, fc, w)
    assert np.corrcoef(tilde, s)[0, 1] > 0.99


def test_multi_component_theta_equals_one_by_one():
    unit, c, fc, w, t1, _ = synth(2)
    t2 = 0.5 * c + np.random.default_rng(9).normal(size=c.size)
    both = np.column_stack([t1, t2])
    r = Residualizer().fit(both, c, fc, w, unit, set(unit))
    tilde = r.residual(both, c, fc, w)
    assert tilde.shape == both.shape
    for j, t in enumerate((t1, t2)):
        rj = Residualizer().fit(t, c, fc, w, unit, set(unit))
        assert np.allclose(tilde[:, j], rj.residual(t, c, fc, w))
    r1 = Residualizer().fit(t1, c, fc, w, unit, set(unit))
    assert r1.residual(t1, c, fc, w).shape == t1.shape  # 1-D in, 1-D out
    with pytest.raises(ValueError, match="components"):
        r.residual(t1, c, fc, w)  # a 2-component fit does not take a 1-component theta


# ------------------------------------------------------------------ natural spline


def test_basis_has_the_expected_shape_and_is_linear_outside_the_knots():
    knots = np.array([0.0, 10.0, 30.0, 60.0, 100.0])
    assert natural_spline_basis(np.linspace(0, 100, 50), knots).shape == (50, 4)
    for lo, hi in ((100.0, 300.0), (-200.0, 0.0)):
        x = np.linspace(lo, hi, 9)
        b = natural_spline_basis(x, knots)
        assert np.abs(np.diff(b, n=2, axis=0)).max() < 1e-9  # zero curvature outside the outer knots


def test_basis_is_continuous_at_the_knots():
    knots = np.array([0.0, 10.0, 30.0, 60.0, 100.0])
    for kn in knots[1:-1]:
        a = natural_spline_basis(np.array([kn - 1e-7, kn + 1e-7]), knots)
        assert np.abs(a[0] - a[1]).max() < 1e-5


def test_basis_rejects_bad_knots():
    with pytest.raises(ValueError):
        natural_spline_basis([1.0], [0.0, 1.0])  # fewer than 3 knots
    with pytest.raises(ValueError):
        natural_spline_basis([1.0], [0.0, 1.0, 1.0])  # repeated knot


# ------------------------------------------------------------------ the dev-units rule (G6.4) and EVAL use


def test_fit_stops_when_a_row_is_from_a_non_dev_unit():
    unit, c, fc, w, theta, _ = synth(4)
    dev = set(unit.tolist()) - {7}
    with pytest.raises(AssertionError, match="outside the allowed"):
        Residualizer().fit(theta, c, fc, w, unit, allowed_units=dev)


def test_eval_cycles_use_the_dev_fit_and_do_not_change_it():
    unit, c, fc, w, theta, _ = synth(6)
    dev = unit < 6
    r = Residualizer().fit(theta[dev], c[dev], fc[dev], w[dev], unit[dev], set(unit[dev]))
    coef = r.coef_.copy()
    tilde_eval = r.residual(theta[~dev], c[~dev], fc[~dev], w[~dev])
    assert np.array_equal(r.coef_, coef)
    assert np.isfinite(tilde_eval).all()
    assert r.fit_units_ == [0, 1, 2, 3, 4, 5]


def test_extrapolation_beyond_the_dev_range_of_c_is_linear():
    unit, c, fc, w, theta, _ = synth(8)
    r = Residualizer().fit(theta, c, fc, w, unit, set(unit))
    cc = np.array([200.0, 300.0, 400.0, 500.0])
    pred = r.predict(cc, np.ones(4, dtype=int), np.tile(w[0], (4, 1)))[:, 0]
    assert np.abs(np.diff(pred, n=2)).max() < 1e-9


def test_unseen_flight_class_stops():
    unit, c, fc, w, theta, _ = synth(1)
    r = Residualizer().fit(theta, c, fc, w, unit, set(unit))
    with pytest.raises(ValueError, match="Fc levels"):
        r.residual(theta[:5], c[:5], np.full(5, 9), w[:5])


def test_bad_inputs_stop():
    unit, c, fc, w, theta, _ = synth(1)
    ok = (theta, c, fc, w, unit, set(unit))
    with pytest.raises(ValueError):
        Residualizer().fit(theta, c, fc, w[:, :3], unit, set(unit))  # wrong number of W columns
    with pytest.raises(ValueError):
        Residualizer().fit(np.where(np.arange(c.size) == 0, np.nan, theta), *ok[1:])
    with pytest.raises(ValueError):
        Residualizer().fit(theta, np.ones_like(c), fc, w, unit, set(unit))  # c has one value: no knots
    with pytest.raises(ValueError):
        Residualizer().fit(theta[:10], c[:10], fc[:10], w[:10], unit[:10], set(unit))  # 10 rows, 12+ columns
    with pytest.raises(RuntimeError):
        Residualizer().residual(theta, c, fc, w)


# ------------------------------------------------------------------ Table P1-B helper


def test_variance_ratio():
    unit, c, fc, w = make_cycles(n_units=10, n_cycles=100, seed=2)
    rng = np.random.default_rng(3)
    theta = np.column_stack(
        [
            nuisance(c, fc, w),  # all nuisance, no noise: ratio ~ 0 (a saturating f is close to the spline span)
            nuisance(c, fc, w) + 3.0 * rng.normal(size=c.size),  # mostly independent signal: ratio ~ 0.9 or more
            np.full(c.size, 2.5),  # constant: NaN
        ]
    )
    r = Residualizer().fit(theta, c, fc, w, unit, set(unit))
    ratio = variance_ratio(theta, r.residual(theta, c, fc, w))
    assert ratio[0] < 0.01
    assert ratio[1] > 0.5
    assert np.isnan(ratio[2])


def test_constants_come_from_the_plan_file():
    assert rz.SPLINE_KNOTS == 5
    assert rz.W_SUMMARIES == ["alt_mean", "alt_max", "mach_mean", "tra_mean", "t2_mean", "t2_max"]
