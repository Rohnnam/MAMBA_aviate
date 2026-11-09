"""P6.5, P6.6, G6.2, G6.4. audit.probes: the ridge probe, the standardization on dev units only, the constants."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from audit import probes
from audit.probes import Probe, constants, fit_standardizer, r2_columns

ROOT = Path(__file__).resolve().parents[1]
DEV = [2, 5, 10, 16]
UNIT = np.repeat([2, 5, 10, 16, 11, 14], [40, 35, 30, 30, 20, 25])
IS_DEV = np.isin(UNIT, DEV)


def world(seed=0, d=8):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((len(UNIT), d))
    y = x @ rng.standard_normal(d) + 0.5 * rng.standard_normal(len(UNIT))
    return x, y


def direct_ridge(alpha, x_tr, y_tr, x_te):
    """Ridge with an unpenalized intercept by the normal equations."""
    mu, ym = x_tr.mean(axis=0), y_tr.mean(axis=0)
    xc = x_tr - mu
    beta = np.linalg.solve(xc.T @ xc + alpha * np.eye(xc.shape[1]), xc.T @ (y_tr - ym))
    return (x_te - mu) @ beta + ym


def test_probe_equals_direct_normal_equations():
    x, y = world()
    p = Probe(x, UNIT, DEV)
    yd, zd, ud = y[p.dev], p.z_dev, p.unit_dev
    sse = np.array([sum(((yd[ud == u] - direct_ridge(a, zd[ud != u], yd[ud != u], zd[ud == u])) ** 2).sum() for u in DEV) for a in p.alphas])
    assert np.allclose(p.louo_sse(yd)[:, 0], sse, rtol=1e-9)
    pred, ia = p.fit_predict(yd)
    assert ia[0] == int(np.argmin(sse))
    assert np.allclose(pred[:, 0], direct_ridge(p.alphas[ia[0]], zd, yd, p.z_eval), rtol=1e-8, atol=1e-10)
    coef, icpt, alpha = p.fit_coef(yd)
    assert alpha == p.alphas[ia[0]]
    assert np.allclose(p.z_eval @ coef + icpt, pred[:, 0], atol=1e-9)


def test_many_columns_equal_one_column_at_a_time():
    x, y = world()
    p = Probe(x, UNIT, DEV)
    cols = np.column_stack([y, -y + 3, np.random.default_rng(1).standard_normal(len(y))])[p.dev]
    pred, ia = p.fit_predict(cols)
    for j in range(3):
        pj, iaj = p.fit_predict(cols[:, [j]])
        assert ia[j] == iaj[0] and np.allclose(pred[:, j], pj[:, 0])


def test_first_alpha_wins_a_tie():
    x, _ = world()
    p = Probe(x, UNIT, DEV)
    assert p.choose_alpha(np.ones(p.n_dev))[0] == 0  # a constant target: every alpha has the same error


def test_alpha_grid_is_the_plan_grid():
    assert np.allclose(Probe(*world()[:1], UNIT, DEV).alphas, np.logspace(-3, 3, 13))
    assert len(constants()["RIDGE_ALPHAS"]) == 13


def test_g64_standardizer_refuses_rows_from_a_non_dev_unit():
    x, _ = world()
    with pytest.raises(AssertionError, match="outside the dev set"):
        fit_standardizer(x, UNIT, DEV)  # all rows, including the EVAL units 11 and 14
    mean, std = fit_standardizer(x[IS_DEV], UNIT[IS_DEV], DEV)
    assert np.allclose(mean, x[IS_DEV].mean(axis=0)) and np.allclose(std, x[IS_DEV].std(axis=0))


def test_g64_no_eval_row_enters_a_fit():
    x, y = world()
    p1 = Probe(x, UNIT, DEV)
    x2 = x.copy()
    x2[~IS_DEV] += 100.0 * np.random.default_rng(5).standard_normal((int((~IS_DEV).sum()), x.shape[1]))  # the EVAL rows change a lot
    p2 = Probe(x2, UNIT, DEV)
    assert np.array_equal(p1.mean_, p2.mean_) and np.array_equal(p1.std_, p2.std_)  # standardization: dev rows only
    assert np.array_equal(p1.z_dev, p2.z_dev)
    c1, i1, a1 = p1.fit_coef(y[p1.dev])
    c2, i2, a2 = p2.fit_coef(y[p2.dev])
    assert np.array_equal(c1, c2) and i1 == i2 and a1 == a2  # the fit: dev rows only
    assert not np.allclose(p1.fit_predict(y[p1.dev])[0], p2.fit_predict(y[p2.dev])[0])  # only the predictions follow the EVAL rows


def test_dimension_without_spread_gets_standard_deviation_one():
    x, y = world()
    x[:, 3] = 7.0
    p = Probe(x, UNIT, DEV)
    assert p.std_[3] == 1.0 and np.all(p.z_dev[:, 3] == 0.0)
    assert np.isfinite(p.fit_predict(y[p.dev])[0]).all()


def test_standardization_uses_population_deviation_of_the_dev_rows():
    x, _ = world()
    p = Probe(x, UNIT, DEV)
    assert np.allclose(p.mean_, x[p.dev].mean(axis=0)) and np.allclose(p.std_, x[p.dev].std(axis=0, ddof=0))


def test_r2_is_one_minus_sse_over_sst_and_can_be_negative():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    assert r2_columns(y, y)[0] == 1.0
    assert r2_columns(y, np.full(4, y.mean()))[0] == 0.0
    assert r2_columns(y, y + 10.0)[0] < -10
    with pytest.raises(ValueError, match="constant"):
        r2_columns(np.ones(4), y)


def test_r2_eval_scores_on_the_eval_mean_and_on_a_mask():
    x, y = world()
    p = Probe(x, UNIT, DEV)
    pred, _ = p.fit_predict(y[p.dev])
    ye = y[~p.dev]
    r_all = p.r2_eval(y[p.dev], ye)[0]
    assert np.isclose(r_all, 1 - ((ye - pred[:, 0]) ** 2).sum() / ((ye - ye.mean()) ** 2).sum())
    m = p.unit_eval == 11
    assert np.isclose(p.r2_eval(y[p.dev], ye, m)[0], 1 - ((ye[m] - pred[m, 0]) ** 2).sum() / ((ye[m] - ye[m].mean()) ** 2).sum())


def test_g62_unit_check_numbers_on_the_unit_structure_of_the_model_file():
    from audit.synthetic import check_g62

    unit = np.repeat([2, 5, 18, 20, 10, 16, 11, 14, 15], [75, 89, 70, 67, 70, 75, 59, 76, 67])
    g = check_g62(unit, [2, 5, 10, 16, 18, 20])
    assert (g["n_dev"], g["n_eval"], g["d"]) == (446, 202, 64)
    assert g["linear_r2_eval"] >= 0.9 and g["noise_r2_eval"] <= 0.05 and g["pass"]


def test_g62_would_catch_a_broken_probe(monkeypatch):
    from audit import synthetic

    class Broken(Probe):
        def fit_predict(self, y_dev):
            pred, ia = super().fit_predict(y_dev)
            return pred[::-1].copy(), ia  # predictions in the wrong order

    monkeypatch.setattr(synthetic, "Probe", Broken)
    unit = np.repeat([2, 5, 18, 20, 10, 16, 11, 14, 15], [75, 89, 70, 67, 70, 75, 59, 76, 67])
    g = synthetic.check_g62(unit, [2, 5, 10, 16, 18, 20])
    assert not g["linear_ok"] and not g["pass"]


def test_constants_are_the_plan_values_and_the_yaml_must_agree(tmp_path):
    c = constants()
    assert (c["N_PERM"], c["P_SIG"], c["SYNTH_R2_TARGET"], c["CLAIM1_MARGIN"], c["SPLINE_KNOTS"]) == (200, 0.05, 0.3, 0.05, 5)
    assert c["CAUSAL_ALPHAS"] == [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0]
    bad = tmp_path / "c.yaml"
    bad.write_text("probe_bench:\n  N_PERM: 100\n", encoding="utf-8")
    with pytest.raises(ValueError, match="N_PERM"):
        constants(bad)
    ok = tmp_path / "ok.yaml"
    ok.write_text("probe_bench:\n  N_PERM: 200\n  W_SUMMARIES: [a, b]\n", encoding="utf-8")
    assert constants(ok)["W_SUMMARIES"] == ["a", "b"]


def test_modules_import_without_torch_and_without_the_analysis_reader():
    first = subprocess.run([sys.executable, "-c", "import sys, audit; print('torch' in sys.modules)"], cwd=ROOT, capture_output=True, text=True)
    if first.stdout.strip() != "False":
        pytest.skip("audit/__init__.py itself imports torch, so this test cannot tell anything about the P6C modules")
    code = ("import sys; import audit.probes, audit.controls, audit.targets, audit.synthetic; "
            "assert 'torch' not in sys.modules, 'torch'; assert 'data.ncmapss_analysis' not in sys.modules, 'analysis reader'")  # fmt: skip
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_module_docstring_names_the_rules():
    assert "G6.4" in probes.__doc__ and "leave-one-unit-out" in probes.__doc__
