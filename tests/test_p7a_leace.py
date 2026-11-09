"""P7.4, G7.2. LEACE wrapper, the ridge probe on dev rows, z_concept, on made-up numbers."""
import numpy as np
import pytest

from audit import erasure, probes


def linear_problem(n=120, d=64, k=6, noise=0.2, seed=0, units=(2, 5, 10, 16)):
    rng = np.random.default_rng(seed)
    unit = np.repeat(np.array(units), n // len(units))
    z = rng.standard_normal((unit.size, k))
    x = z @ rng.standard_normal((k, d)) + noise * rng.standard_normal((unit.size, d))
    return x, z, unit, sorted(set(units))


def test_ridge_dev_reads_a_linear_signal_and_a_pure_noise_target():
    x, z, unit, dev = linear_problem()
    out = erasure.ridge_dev(x, z, unit, dev)
    assert min(out["r2_in_sample"]) > 0.9 and min(out["r2_louo"]) > 0.8
    noise = np.random.default_rng(5).standard_normal((unit.size, 1))
    assert erasure.ridge_dev(x, noise, unit, dev)["r2_louo"][0] < 0.1


def test_ridge_dev_picks_the_same_alpha_as_the_probe_class():
    x, z, unit, dev = linear_problem(n=160, units=(2, 5, 10, 16))
    eval_x = np.random.default_rng(9).standard_normal((20, x.shape[1]))
    big_x = np.vstack([x, eval_x])
    big_unit = np.concatenate([unit, np.full(20, 11)])
    probe = probes.Probe(big_x, big_unit, dev)
    ia = probe.choose_alpha(z)
    mine = erasure.ridge_dev(x, z, unit, dev)["alpha"]
    assert mine == [float(probe.alphas[i]) for i in ia]


def test_ridge_dev_refuses_a_row_of_a_non_dev_unit():
    x, z, unit, dev = linear_problem()
    with pytest.raises(AssertionError):
        erasure.ridge_dev(x, z, unit, dev[:-1])


def test_g72_passes_after_leace_and_the_probe_was_strong_before():
    x, z, unit, dev = linear_problem()
    rec = erasure.check_g72(x, z, unit, dev)
    assert rec["pass"] is True and rec["max_in_sample_r2_after"] <= 0.01
    assert min(rec["before"]["r2_in_sample"]) > 0.9
    assert rec["mean_abs_change_of_r"] > 0


def test_g72_fails_if_nothing_is_erased(monkeypatch):
    class Identity:
        def __call__(self, x):
            return x

    x, z, unit, dev = linear_problem()
    monkeypatch.setattr(erasure, "fit_leace", lambda *a, **k: _IdentityTorch())
    assert erasure.check_g72(x, z, unit, dev)["pass"] is False


class _IdentityTorch:
    def __call__(self, x):
        return x


def test_g72_threshold_is_the_plan_value():
    assert erasure.G72_MAX_R2 == 0.01


def test_apply_leace_gives_float64_numpy_of_the_same_shape_and_works_on_new_rows():
    x, z, unit, dev = linear_problem()
    eraser = erasure.fit_leace(x, z)
    new = np.random.default_rng(3).standard_normal((15, x.shape[1])).astype(np.float32)
    out = erasure.apply_leace(eraser, new)
    assert out.shape == new.shape and out.dtype == np.float64
    assert erasure.apply_leace(eraser, x).shape == x.shape


def test_leace_fit_on_many_rows_also_empties_new_rows_of_the_same_linear_relation():
    """With many rows the eraser transfers to new rows. (With 446 dev rows and 64 dimensions it transfers only in part: that is what P7 measures on EVAL.)"""
    n = 2000
    x, z, unit, dev = linear_problem(n=n)
    eraser = erasure.fit_leace(x, z)
    r0 = np.random.default_rng(0)
    r0.standard_normal((n, 6))
    mix = r0.standard_normal((6, 64))
    rng = np.random.default_rng(11)
    z_new = rng.standard_normal((400, 6))
    x_new = z_new @ mix + 0.2 * rng.standard_normal((400, 64))
    erased = erasure.apply_leace(eraser, x_new)
    unit_new = np.repeat(np.array([2, 5, 10, 16]), 100)
    after = erasure.ridge_dev(erased, z_new, unit_new, [2, 5, 10, 16])
    assert max(after["r2_louo"]) < 0.02  # held-out R2 (the in-sample R2 of 64 features on 400 rows is about 64 / 400 for pure noise)


def test_z_concept_has_mean_zero_and_unit_deviation_on_the_dev_rows():
    w = np.random.default_rng(0).standard_normal((50, 6)) * 5 + 3
    unit = np.repeat([2, 5], 25)
    z = erasure.z_concept(w, unit, [2, 5])
    assert np.allclose(z.mean(axis=0), 0, atol=1e-12) and np.allclose(z.std(axis=0), 1, atol=1e-12)
    with pytest.raises(AssertionError):
        erasure.z_concept(w, unit, [2])


def test_fit_leace_checks_shapes():
    with pytest.raises(ValueError):
        erasure.fit_leace(np.zeros((10, 4)), np.zeros((9, 2)))
