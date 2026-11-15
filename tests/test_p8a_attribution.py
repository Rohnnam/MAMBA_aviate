"""P8.6, P8.7, G8.4 (the arithmetic; the real 20 flights run on the laptop). Integrated gradients and the monitoring share."""
import numpy as np
import pytest

from audit import attribution as at
from audit import p8_constants as pc


def toy(seed=0, T=40):
    rng = np.random.default_rng(seed)
    w = {"operational": rng.normal(size=(T, 2)), "monitoring": rng.normal(size=(T, 3)), "mixed": rng.normal(size=(T, 1))}

    def fn(xd):
        z = 0.2 * sum(float((w[k] * xd[k]).sum()) for k in w)
        f = np.tanh(z) + 0.1 * z * z
        df = (1 - np.tanh(z) ** 2) + 0.2 * z
        return f, {k: df * 0.2 * w[k] for k in w}

    x = {k: rng.normal(size=v.shape) for k, v in w.items()}
    return fn, x, w


def test_linear_function_is_exact_for_any_steps():
    rng = np.random.default_rng(1)
    w = rng.normal(size=(10, 4))
    fn = lambda xd: (float((w * xd["monitoring"]).sum()), {"monitoring": w})
    x = {"monitoring": rng.normal(size=(10, 4))}
    for steps in (1, 2, 32):
        r = at.integrated_gradients(fn, x, steps)
        assert np.allclose(r["attr"]["monitoring"], w * x["monitoring"], atol=1e-12)
        assert r["rel_error"] < 1e-12


def test_G84_completeness_holds_at_ig_steps_on_a_smooth_function():
    c = pc.constants()
    fn, x, _ = toy()
    r = at.integrated_gradients(fn, x, c["IG_STEPS"])
    assert at.completeness_ok(r, c["IG_COMPLETENESS_TOL"])
    r1 = at.integrated_gradients(fn, x, 1)
    assert r["rel_error"] <= r1["rel_error"]  # more steps do not make it worse here


def test_completeness_ok_is_the_plan_inequality():
    res = dict(sum_attr=1.049, delta=1.0)
    assert at.completeness_ok(res, 0.05)
    res = dict(sum_attr=1.051, delta=1.0)
    assert not at.completeness_ok(res, 0.05)
    assert at.completeness_ok(dict(sum_attr=0.0, delta=0.0), 0.05)  # |0| <= 0


def test_baseline_is_zero_by_default_and_a_given_baseline_is_used():
    fn, x, _ = toy(2)
    r0 = at.integrated_gradients(fn, x, 16)
    base = {k: np.zeros_like(v) for k, v in x.items()}
    r1 = at.integrated_gradients(fn, x, 16, baseline=base)
    assert r0["sum_attr"] == pytest.approx(r1["sum_attr"])
    assert r0["logit_base"] == pytest.approx(fn(base)[0])
    base2 = {k: 0.5 * np.ones_like(v) for k, v in x.items()}
    r2 = at.integrated_gradients(fn, x, 16, baseline=base2)
    assert r2["logit_base"] == pytest.approx(fn(base2)[0]) and r2["sum_attr"] != pytest.approx(r0["sum_attr"])


def test_monitoring_share_by_hand():
    attr = {"operational": np.array([[1.0, -1.0]]), "monitoring": np.array([[-2.0, 0.5]]), "mixed": np.array([[0.5, 0.0]])}
    # health = 2.5 + 0.5 = 3.0 ; all = 2 + 3 = 5 ; m = 0.6
    assert at.monitoring_share(attr) == pytest.approx(0.6)
    assert np.isnan(at.monitoring_share({k: np.zeros((2, 2)) for k in attr}))
    assert at.monitoring_share({"operational": np.ones((1, 1))}) == 0.0


def test_monitoring_share_uses_absolute_values_so_signs_cannot_cancel():
    attr = {"operational": np.array([[1.0]]), "monitoring": np.array([[1.0], [-1.0]]), "mixed": np.zeros((1, 1))}
    assert at.monitoring_share(attr) == pytest.approx(2.0 / 3.0)


def test_torch_fn_matches_the_analytic_gradient():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    w = {"operational": rng.normal(size=(7, 2)), "monitoring": rng.normal(size=(7, 3)), "mixed": rng.normal(size=(7, 1))}

    def logit_of(ts):
        z = sum((torch.as_tensor(w[k], dtype=ts[k].dtype) * ts[k]).sum() for k in w)
        return torch.tanh(0.3 * z)

    fn = at.torch_fn(logit_of, device="cpu")
    x = {k: rng.normal(size=v.shape) for k, v in w.items()}
    f, g = fn(x)
    z = 0.3 * sum(float((w[k] * x[k]).sum()) for k in w)
    assert f == pytest.approx(np.tanh(z), abs=1e-5)
    for k in w:
        assert np.allclose(g[k], (1 - np.tanh(z) ** 2) * 0.3 * w[k], atol=1e-5)
    r = at.integrated_gradients(fn, x, 32)
    assert r["rel_error"] < 0.05


# ------------------------------------------------------------------------------------------------ batched version
def _toy_batch(seed=0, T=40):
    fn, x, w = toy(seed, T)

    def fn_batch(points):
        k = next(iter(points.values())).shape[0]
        logits, grads = np.zeros(k), {g: np.zeros_like(points[g]) for g in points}
        for i in range(k):
            f, gr = fn({g: points[g][i] for g in points})
            logits[i] = f
            for g in points:
                grads[g][i] = gr[g]
        return logits, grads

    return fn, fn_batch, x


@pytest.mark.parametrize("chunk", [1, 3, 4, 32, 100])
def test_batched_equals_single_point_version(chunk):
    fn, fn_batch, x = _toy_batch(3)
    a = at.integrated_gradients(fn, x, 32)
    b = at.integrated_gradients_batched(fn_batch, x, 32, chunk=chunk)
    for g in x:
        assert np.allclose(a["attr"][g], b["attr"][g], atol=1e-12)
    assert b["logit_x"] == pytest.approx(a["logit_x"]) and b["logit_base"] == pytest.approx(a["logit_base"])
    assert b["sum_attr"] == pytest.approx(a["sum_attr"]) and b["rel_error"] == pytest.approx(a["rel_error"])


def test_batched_with_a_baseline_and_bad_arguments():
    fn, fn_batch, x = _toy_batch(4)
    base = {k: 0.3 * np.ones_like(v) for k, v in x.items()}
    a = at.integrated_gradients(fn, x, 16, baseline=base)
    b = at.integrated_gradients_batched(fn_batch, x, 16, chunk=5, baseline=base)
    assert b["sum_attr"] == pytest.approx(a["sum_attr"])
    with pytest.raises(ValueError):
        at.integrated_gradients_batched(fn_batch, x, 0)
    with pytest.raises(ValueError):
        at.integrated_gradients_batched(fn_batch, x, 4, chunk=0)


def test_torch_fn_batch_matches_the_analytic_gradient_and_the_single_version():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    w = {"operational": rng.normal(size=(7, 2)), "monitoring": rng.normal(size=(7, 3)), "mixed": rng.normal(size=(7, 1))}

    def logit_of_batch(ts):
        z = sum((torch.as_tensor(w[k], dtype=ts[k].dtype) * ts[k]).sum(dim=(1, 2)) for k in ts)
        return torch.tanh(0.3 * z) + 0.05 * z * z

    def logit_of(ts):
        z = sum((torch.as_tensor(w[k], dtype=ts[k].dtype) * ts[k]).sum() for k in ts)
        return torch.tanh(0.3 * z) + 0.05 * z * z

    x = {k: rng.normal(size=v.shape) for k, v in w.items()}
    fb = at.torch_fn_batch(logit_of_batch, device="cpu", dtype=torch.float64)
    f1 = at.torch_fn(logit_of, device="cpu", dtype=torch.float64)
    a = at.integrated_gradients(f1, x, 32)
    b = at.integrated_gradients_batched(fb, x, 32, chunk=4)
    for g in x:
        assert np.allclose(a["attr"][g], b["attr"][g], atol=1e-10)
    assert b["rel_error"] == pytest.approx(a["rel_error"], abs=1e-10)


def test_torch_fn_batch_splits_a_batch_that_runs_out_of_memory():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(1)
    w = {"monitoring": rng.normal(size=(6, 3)), "operational": rng.normal(size=(6, 2))}
    calls = []

    def logit_of_batch(ts):
        k = ts["monitoring"].shape[0]
        calls.append(k)
        if k > 2:
            raise torch.cuda.OutOfMemoryError("simulated")
        z = sum((torch.as_tensor(w[g], dtype=ts[g].dtype) * ts[g]).sum(dim=(1, 2)) for g in ts)
        return torch.tanh(0.3 * z)

    x = {g: rng.normal(size=v.shape) for g, v in w.items()}
    fb = at.torch_fn_batch(logit_of_batch, device="cpu", dtype=torch.float64)
    big = at.integrated_gradients_batched(fb, x, 16, chunk=8)
    assert max(c for c in calls if c <= 2) <= 2 and 8 in calls  # it tried 8, then split down to 2
    ref = at.integrated_gradients_batched(fb, x, 16, chunk=1)
    for g in x:
        assert np.allclose(big["attr"][g], ref["attr"][g], atol=1e-10)

    def always_fails(ts):
        raise torch.cuda.OutOfMemoryError("simulated")

    with pytest.raises(torch.cuda.OutOfMemoryError):
        at.torch_fn_batch(always_fails, device="cpu", dtype=torch.float64)({g: v[None] for g, v in x.items()})


# ------------------------------------------------------------------------------------------------ DEC-60: the quadrature rule
def test_nodes_and_weights():
    for rule in at.IG_RULES:
        for n in (1, 2, 5, 32, 64):
            a, w = at.ig_nodes(rule, n)
            assert len(a) == len(w) == n and np.all((a > 0) & (a < 1)) and w.sum() == pytest.approx(1.0, abs=1e-12)
    a, w = at.ig_nodes("midpoint", 4)
    assert np.allclose(a, [0.125, 0.375, 0.625, 0.875]) and np.allclose(w, 0.25)
    a, w = at.ig_nodes("gauss_legendre", 5)  # exact for polynomials up to degree 2n - 1 = 9
    for d in range(10):
        assert (w * a ** d).sum() == pytest.approx(1.0 / (d + 1), abs=1e-12)
    with pytest.raises(ValueError):
        at.ig_nodes("simpson", 4)
    with pytest.raises(ValueError):
        at.ig_nodes("midpoint", 0)


def test_gauss_legendre_is_more_accurate_than_the_midpoint_rule_on_a_sharp_function():
    rng = np.random.default_rng(0)
    x = {"monitoring": rng.normal(size=(30, 4))}
    w = rng.normal(size=(30, 4))
    s = 30.0 / abs(float((w * x["monitoring"]).sum()))  # the logit goes from 0 to tanh(30) within a short part of the path

    def fn(xd):
        u = s * float((w * xd["monitoring"]).sum())
        return float(np.tanh(u)), {"monitoring": (1 - np.tanh(u) ** 2) * s * w}

    for n in (16, 32):
        mid = at.integrated_gradients(fn, x, n, rule="midpoint")["rel_error"]
        gl = at.integrated_gradients(fn, x, n, rule="gauss_legendre")["rel_error"]
        assert gl < mid / 10, (n, mid, gl)
    # the default is still the midpoint rule (DEC-59), so nothing written before DEC-60 changes meaning
    d = at.integrated_gradients(fn, x, 16)
    assert d["sum_attr"] == pytest.approx(at.integrated_gradients(fn, x, 16, rule="midpoint")["sum_attr"])


def test_batched_gauss_legendre_equals_the_single_point_version():
    fn, x, w = toy(3, T=12)

    def fn_batch(points):
        k = next(iter(points.values())).shape[0]
        outs = [fn({g: points[g][i] for g in points}) for i in range(k)]
        return np.array([o[0] for o in outs]), {g: np.stack([o[1][g] for o in outs]) for g in points}

    a = at.integrated_gradients(fn, x, 24, rule="gauss_legendre")
    for chunk in (1, 5, 24, 40):
        b = at.integrated_gradients_batched(fn_batch, x, 24, chunk=chunk, rule="gauss_legendre")
        assert b["sum_attr"] == pytest.approx(a["sum_attr"], abs=1e-10)
        for g in x:
            assert np.allclose(b["attr"][g], a["attr"][g], atol=1e-10)


def test_p8_uses_gauss_legendre_with_the_plan_fallback_node_count():
    c = pc.constants()
    assert pc.ig_settings() == ("gauss_legendre", c["IG_STEPS_FALLBACK"]) == ("gauss_legendre", 64)
    assert pc.IG_RULE in at.IG_RULES
