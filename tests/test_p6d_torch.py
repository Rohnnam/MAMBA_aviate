"""P6.11, P6.12. The torch parts of audit.causal and audit.variance (hooks, steering, per-flight statistics).

Part 1 uses a small made-up network and needs only torch. Part 2 uses the real model classes of the repository (reference mixer, CPU, made-up numbers from
tests/p6_synth.py, no real data) and is skipped where the repository is not there. Run in its own pytest process: part 2 checks that data.ncmapss_analysis
(theta, X_v) is never loaded."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from audit import causal, variance  # noqa: E402

ALPHAS = [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0]
D = 6


# ---------------------------------------------------------------------------------------------------- a small made-up network
class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.lin = nn.Linear(d, d)

    def forward(self, x):
        return x + torch.tanh(self.lin(x))


class TupleBlock(Block):
    def forward(self, x):
        return (super().forward(x), "extra")


class Toy(nn.Module):
    """3-feature input -> d -> n blocks -> mean over the valid steps -> linear head. inp = {"x": (b, T, 3), "length_mask": (b, T) True = valid}."""

    def __init__(self, n_blocks=4, tuple_blocks=False, fail_on_call=None, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.inp = nn.Linear(3, D)
        self.health_blocks = nn.ModuleList([(TupleBlock if tuple_blocks else Block)(D) for _ in range(n_blocks)])
        self.head = nn.Linear(D, 1)
        self.tuple_blocks, self.fail_on_call, self.calls = tuple_blocks, fail_on_call, 0

    def forward(self, inp, shift_after=None, shift=None):
        self.calls += 1
        if self.fail_on_call is not None and self.calls == self.fail_on_call:
            raise RuntimeError("made-up failure")
        h = self.inp(inp["x"])
        for i, blk in enumerate(self.health_blocks, 1):
            h = blk(h)
            h = h[0] if self.tuple_blocks else h
            if shift_after == i:
                h = h + shift  # the same intervention, written by hand
        m = inp["length_mask"].to(h.dtype).unsqueeze(-1)
        return {"rul": self.head((h * m).sum(1) / m.sum(1)).squeeze(-1), "pooled_last": (h * m).sum(1) / m.sum(1)}


def make_batches(lengths, batch_size, seed=1, pad_value=1e3):
    """Ragged flights, padded at the end with a large value that must never count."""
    rng = np.random.default_rng(seed)
    T = max(lengths)
    xs, masks = [], []
    for n in lengths:
        x = np.full((T, 3), pad_value, dtype=np.float32)
        x[:n] = rng.standard_normal((n, 3)).astype(np.float32)
        xs.append(x)
        masks.append(np.arange(T) < n)
    out = []
    for s in range(0, len(lengths), batch_size):
        sl = slice(s, s + batch_size)
        out.append((np.arange(len(lengths))[sl] + 1000, {"x": torch.tensor(np.stack(xs[sl])), "length_mask": torch.tensor(np.stack(masks[sl]))}))
    return out


def plan_of(blocks, seed=2):
    rng = np.random.default_rng(seed)
    comps = []
    for blk in blocks:
        u = rng.standard_normal(D)
        u /= np.linalg.norm(u)
        comps.append({"component": f"c_{blk}", "block": blk, "u": u.tolist(), "dev_std": rng.uniform(0.5, 2.0, D).tolist(), "sigma": float(rng.uniform(0.5, 1.5)), "expected_sign": 1})
    return {"alphas": ALPHAS, "components": comps}


LENGTHS = [5, 9, 3, 12, 7, 12, 4]


# ---------------------------------------------------------------------------------------------------- steering
def test_a_shift_after_the_last_block_moves_the_pooled_output_and_the_rul_by_exactly_the_vector():
    model = Toy(n_blocks=3).eval()
    plan = plan_of(["h3"])
    pos, base, preds = causal.run_steering(model, list(model.health_blocks), make_batches(LENGTHS, 3), plan, torch.device("cpu"))
    comp = plan["components"][0]
    w = model.head.weight.detach().numpy()[0].astype(np.float64)
    for ia, alpha in enumerate(ALPHAS):
        v = causal.steering_vector(alpha, comp["sigma"], comp["u"], comp["dev_std"])
        np.testing.assert_allclose(preds[0, ia] - base, np.full(len(LENGTHS), v @ w), atol=2e-5)  # linear head: exactly delta . w for every flight
    assert pos.tolist() == list(np.arange(len(LENGTHS)) + 1000)


@pytest.mark.parametrize("tuple_blocks", [False, True])
@pytest.mark.parametrize("block", ["h1", "h2", "h3"])
def test_steering_equals_a_hand_written_shift_inside_the_network(block, tuple_blocks):
    model = Toy(n_blocks=4, tuple_blocks=tuple_blocks).eval()
    plan = plan_of([block])
    batches = make_batches(LENGTHS, 4)
    _, base, preds = causal.run_steering(model, list(model.health_blocks), batches, plan, torch.device("cpu"))
    comp = plan["components"][0]
    with torch.no_grad():
        for ia, alpha in enumerate(ALPHAS):
            delta = torch.tensor(causal.steering_vector(alpha, comp["sigma"], comp["u"], comp["dev_std"]), dtype=torch.float32)
            want = np.concatenate([model(inp, shift_after=int(block[1]), shift=delta)["rul"].numpy() for _, inp in batches])
            np.testing.assert_allclose(preds[0, ia], want, atol=1e-5)
    np.testing.assert_array_equal(preds[0, ALPHAS.index(0.0)], base)  # alpha = 0 is the base pass


def test_the_base_pass_is_a_plain_forward_pass_and_the_shift_is_not_zero():
    model = Toy(n_blocks=4).eval()
    plan = plan_of(["h1", "h2"])
    batches = make_batches(LENGTHS, 3)
    _, base, preds = causal.run_steering(model, list(model.health_blocks), batches, plan, torch.device("cpu"))
    with torch.no_grad():
        np.testing.assert_allclose(base, np.concatenate([model(inp)["rul"].numpy() for _, inp in batches]), atol=1e-6)
    assert preds.shape == (2, len(ALPHAS), len(LENGTHS))
    assert np.abs(preds[:, ALPHAS.index(2.0)] - base).max() > 1e-4 and np.abs(preds[:, ALPHAS.index(-2.0)] - base).max() > 1e-4


def test_the_padded_steps_do_not_matter_for_the_pooled_shift():
    model = Toy(n_blocks=3).eval()
    plan = plan_of(["h3"])
    a = causal.run_steering(model, list(model.health_blocks), make_batches(LENGTHS, 7, pad_value=1e3), plan, torch.device("cpu"))
    b = causal.run_steering(model, list(model.health_blocks), make_batches(LENGTHS, 7, pad_value=-50.0), plan, torch.device("cpu"))
    np.testing.assert_allclose(a[2], b[2], atol=1e-5)


def test_no_hook_is_left_after_a_run_or_after_an_error():
    model = Toy(n_blocks=4).eval()
    blocks = list(model.health_blocks)
    plan = plan_of(["h1", "h3"])
    causal.run_steering(model, blocks, make_batches(LENGTHS, 3), plan, torch.device("cpu"))
    assert all(len(b._forward_hooks) == 0 for b in blocks)
    bad = Toy(n_blocks=4, fail_on_call=2).eval()  # the base pass is call 1, the first steered pass is call 2
    with pytest.raises(RuntimeError, match="made-up failure"):
        causal.run_steering(bad, list(bad.health_blocks), make_batches(LENGTHS, 3), plan, torch.device("cpu"))
    assert all(len(b._forward_hooks) == 0 for b in bad.health_blocks)


def test_summary_of_a_steering_run_has_the_sign_of_the_head():
    model = Toy(n_blocks=3).eval()
    plan = plan_of(["h3"])
    _, _, preds = causal.run_steering(model, list(model.health_blocks), make_batches(LENGTHS, 3), plan, torch.device("cpu"))
    comp = plan["components"][0]
    effect = float(np.asarray(comp["u"]) @ (np.asarray(comp["dev_std"]) * model.head.weight.detach().numpy()[0].astype(np.float64)))
    s = causal.summarize(ALPHAS, preds[0], int(np.sign(effect)))
    assert s["monotonic_expected"] == 1.0 and s["monotonic_opposite"] == 0.0 and s["share_slope_expected_sign"] == 1.0
    assert s["slope_mean"] == pytest.approx(comp["sigma"] * effect, rel=1e-3)  # RUL per sigma


# ---------------------------------------------------------------------------------------------------- per-flight statistics
def brute(model, batches):
    rows = []
    with torch.no_grad():
        for _, inp in batches:
            for b in range(inp["x"].shape[0]):
                one = {"x": inp["x"][b:b + 1], "length_mask": inp["length_mask"][b:b + 1]}
                n = int(inp["length_mask"][b].sum())
                one = {"x": one["x"][:, :n], "length_mask": one["length_mask"][:, :n]}  # this flight alone, no padding at all
                h = model.inp(one["x"])
                for blk in model.health_blocks:
                    h = blk(h)
                rows.append(h[0].double().numpy())
    return rows


@pytest.mark.parametrize("batch_size", [1, 3, 7])
def test_block_statistics_equal_a_flight_by_flight_calculation(batch_size):
    model = Toy(n_blocks=4).eval()
    pos, counts, means, variances = variance.collect_block_stats(model, model.health_blocks[-1], make_batches(LENGTHS, batch_size))
    flights = brute(model, make_batches(LENGTHS, batch_size))
    assert pos.tolist() == list(np.arange(len(LENGTHS)) + 1000) and counts.tolist() == LENGTHS
    for i, f in enumerate(flights):
        np.testing.assert_allclose(means[i], f.mean(axis=0), atol=1e-5)
        np.testing.assert_allclose(variances[i], f.var(axis=0), atol=1e-5)
    dec = variance.decompose(counts, means, variances)
    allx = np.concatenate(flights)
    assert dec["total_sum"] == pytest.approx(allx.var(axis=0).sum(), rel=1e-4) and dec["n_steps"] == sum(LENGTHS)
    assert dec["within_fraction"] + dec["between_fraction"] == pytest.approx(1.0)


def test_block_statistics_remove_their_hook_and_handle_tuple_output():
    model = Toy(n_blocks=4, tuple_blocks=True).eval()
    variance.collect_block_stats(model, model.health_blocks[-1], make_batches(LENGTHS, 3))
    assert all(len(b._forward_hooks) == 0 for b in model.health_blocks)
    a = variance.collect_block_stats(model, model.health_blocks[-1], make_batches(LENGTHS, 3))
    assert a[2].shape == (len(LENGTHS), D) and np.isfinite(a[2]).all()


# ---------------------------------------------------------------------------------------------------- part 2: the real model classes
@pytest.fixture(scope="module")
def real(tmp_path_factory):
    ex = pytest.importorskip("audit.extract")
    synth = pytest.importorskip("p6_synth")
    train = pytest.importorskip("train.train_ncmapss")
    store, stats = synth.make_store(tmp_path_factory.mktemp("data"))
    y_mean, y_std = train.y_statistics(store, store.indices("train"))
    spec = {s.id: s for s in ex.all_specs()}["FstarN_ds02_s0"]
    torch.manual_seed(11)
    model = ex.build_model(spec, y_mean, y_std, "ref").float().eval()
    return ex, store, stats, spec, model


def real_eval_batches(real, batch_size=4):
    ex, store, stats, spec, _ = real
    ds = ex.make_datasets(spec, store, stats)["eval"]
    return ds, lambda: causal.eval_batches(ds, torch.device("cpu"), ex.health_width(spec), batch_size)


def test_real_model_per_flight_means_equal_the_pooled_h4_of_the_extraction(real):
    ex, store, stats, spec, model = real
    ds, batches = real_eval_batches(real)
    pos, counts, means, variances = variance.collect_block_stats(model, model.backbone.health_blocks[-1], batches())
    arrays = ex.extract_arrays(model, ex.tap_modules(model), ex.make_datasets(spec, store, stats), store.n_segments, torch.device("cpu"), ex.health_width(spec), 4)
    np.testing.assert_allclose(means, arrays["h4"][pos].astype(np.float64), rtol=1e-4, atol=1e-5)  # the valid steps are the pooled ones
    assert np.array_equal(np.sort(pos), np.sort(ds.index)) and (counts >= 1).all() and (variances >= 0).all()
    assert variance.ANALYSIS_MODULE not in sys.modules


def test_real_model_steering_moves_the_pooled_block_output_by_exactly_the_vector(real):
    ex, store, stats, spec, model = real
    bb = model.backbone
    ds, batches = real_eval_batches(real)
    d = int(model.d_model)
    rng = np.random.default_rng(5)
    u = rng.standard_normal(d)
    u /= np.linalg.norm(u)
    plan = {"alphas": ALPHAS, "components": [{"component": "x", "block": "h2", "u": u.tolist(), "dev_std": rng.uniform(0.5, 2.0, d).tolist(), "sigma": 1.3, "expected_sign": 1}]}
    comp = plan["components"][0]
    for _, inp in batches():
        delta = torch.tensor(causal.steering_vector(1.5, comp["sigma"], comp["u"], comp["dev_std"]), dtype=torch.float32)
        seen = {}

        def record(_m, _a, out):
            seen["h"] = (out[0] if isinstance(out, (tuple, list)) else out).detach()

        with torch.no_grad():
            h0 = bb.health_blocks[1].register_forward_hook(record)
            model(inp)
            h0.remove()
            plain = bb.pool(seen["h"], inp["length_mask"])
            steer = bb.health_blocks[1].register_forward_hook(causal.steer_hook(delta))
            rec = bb.health_blocks[1].register_forward_hook(record)  # registered after the steering hook: sees the steered output
            model(inp)
            steer.remove()
            rec.remove()
            moved = bb.pool(seen["h"], inp["length_mask"])
        np.testing.assert_allclose((moved - plain).numpy(), np.broadcast_to(delta.numpy(), plain.shape), atol=1e-4)
        break
    pos, base, preds = causal.run_steering(model, list(bb.health_blocks), batches(), plan, torch.device("cpu"))
    arrays = ex.extract_arrays(model, ex.tap_modules(model), ex.make_datasets(spec, store, stats), store.n_segments, torch.device("cpu"), ex.health_width(spec), 4)
    np.testing.assert_allclose(base, arrays["rul"][pos], atol=1e-4)  # alpha = 0 reproduces the RUL of the extraction
    np.testing.assert_array_equal(preds[0, ALPHAS.index(0.0)], base)
    assert np.abs(preds[0, -1] - base).max() > 0 and all(len(b._forward_hooks) == 0 for b in bb.health_blocks)
    assert causal.ANALYSIS_MODULE not in sys.modules


# Added at lock-P6 (DEC-54 f). G6.3 asserts what the code under test loads. In one shared pytest process an older test can have imported
# data.ncmapss_analysis already. The module is taken out for each test here, and monkeypatch puts it back after the test.
import pytest as _p6l_pytest  # noqa: E402
import sys as _p6l_sys  # noqa: E402


@_p6l_pytest.fixture(autouse=True)
def _analysis_reader_not_loaded(monkeypatch):
    monkeypatch.delitem(_p6l_sys.modules, "data.ncmapss_analysis", raising=False)
