"""P8.1, P8.6 (torch part). forward_all, the logit function of integrated gradients, and the OOF reproduction check.

The model here is a small stand-in with the interface of FleetState (input dict -> binary_logit, issue_logits, R; causal in time; masked mean for R).
It is not F*. What is tested is the glue: order of the flights, padding independence, bf16 against fp32, the K-point batch, and that
integrated gradients through `ig_logit_fn` obey completeness. The real F* is exercised by G8.4 and by audit.oof on the laptop.
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("data.datasets")

from torch import nn  # noqa: E402

from audit import attribution as at  # noqa: E402
from audit import oof  # noqa: E402
from audit import p8_model as pmod  # noqa: E402

OP = [18, 19, 20, 21, 22]
MIX = [6, 9]
MON = [i for i in range(23) if i not in OP and i not in MIX]


def groups():
    return {"operational": torch.tensor(OP), "monitoring": torch.tensor(MON), "mixed": torch.tensor(MIX)}


class Toy(nn.Module):
    """Causal stand-in: h_t = tanh(W [x_t, m_t, cumulative mean of the context so far]); R = masked mean of h."""

    def __init__(self, d=8, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.ctx = nn.Linear(2 * len(OP), d)
        self.health = nn.Linear(2 * (len(MON) + len(MIX)) + d, d)
        self.head = nn.Linear(d, 1)
        self.issue = nn.Linear(d, 19)
        for p in self.parameters():
            p.data = torch.randn(p.shape, generator=g) * 0.4

    def forward(self, inp):
        def cat(gs):
            x = torch.cat([inp[f"x_{g}"] for g in gs], -1)
            return torch.cat([x, torch.cat([inp[f"m_{g}"] for g in gs], -1).to(x.dtype)], -1)

        c = torch.tanh(self.ctx(cat(["operational"])))
        cs = torch.cumsum(c, 1) / torch.arange(1, c.shape[1] + 1, device=c.device).view(1, -1, 1)  # causal
        h = torch.tanh(self.health(torch.cat([cat(["monitoring", "mixed"]), cs], -1)))
        m = inp["length_mask"].to(torch.float32).unsqueeze(-1)
        r = (h.float() * m).sum(1) / m.sum(1).clamp(min=1.0)
        return {"binary_logit": self.head(r.to(self.head.weight.dtype)).squeeze(-1), "issue_logits": self.issue(r.to(self.head.weight.dtype)), "R": r}


def make_item(mi, t, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(t, 23)).astype(np.float32)
    miss = rng.random((t, 23)) < 0.05
    x[miss] = 0.0
    return {
        "x": x, "miss": miss, "phase": np.zeros(t, dtype=np.int64), "y_binary": int(mi % 2), "y_class": int(1 + mi % 19) if mi % 2 else 0,
        "master_index": int(mi), "fold": 1,
    }


class ToyDs:
    def __init__(self, lengths):
        self.ids = [100 + i for i in range(len(lengths))]
        self.items = {mi: make_item(mi, t, mi) for mi, t in zip(self.ids, lengths)}

    def __len__(self):
        return len(self.ids)

    def item(self, mi):
        return self.items[mi]

    def __getitem__(self, i):
        return self.items[self.ids[i]]


def test_run_id_and_lr_tag():
    assert pmod.lr_tag(0.001) == "1e-3" and pmod.lr_tag(3e-4) == "3e-4" and pmod.lr_tag(1e-5) == "1e-5"
    spec = {"model": "A1x_d64_m1", "lr": 0.001}
    assert pmod.run_id(spec, 0) == "A1x_d64_m1_lr1e-3_dev0_s0"
    assert pmod.run_id(spec, 3, seed=2) == "A1x_d64_m1_lr1e-3_dev3_s2"


def test_forward_all_order_keys_and_padding_independence():
    ds = ToyDs([30, 12, 25, 40, 7, 18, 33])
    model = Toy().eval()
    dev = torch.device("cpu")
    res = pmod.forward_all(model, ds, groups(), dev, batch_size=3, precision="fp32")
    assert res["master_index"].tolist() == ds.ids
    assert res["R"].shape == (7, 8) and res["issue_logits"].shape == (7, 19)
    assert np.allclose(res["prob"], 1 / (1 + np.exp(-res["logit"].astype(np.float64))), atol=1e-6)
    single = pmod.forward_all(model, ds, groups(), dev, batch_size=1, precision="fp32")  # no padding at all
    assert np.allclose(res["R"], single["R"], atol=1e-5)
    assert np.allclose(res["logit"], single["logit"], atol=1e-5)
    assert res["y_binary"].tolist() == [mi % 2 for mi in ds.ids]


def test_bf16_pass_runs_and_is_close_to_fp32():
    ds = ToyDs([20, 31, 9, 14])
    model = Toy().eval()
    dev = torch.device("cpu")
    a = pmod.forward_all(model, ds, groups(), dev, batch_size=2, precision="fp32")
    b = pmod.forward_all(model, ds, groups(), dev, batch_size=2, precision="bf16")
    assert np.allclose(a["prob"], b["prob"], atol=0.05)
    assert np.isfinite(b["R"]).all()
    with pytest.raises(ValueError):
        pmod.forward_all(model, ds, groups(), dev, precision="fp16")


def test_ig_logit_fn_batch_equals_single_and_obeys_completeness():
    ds = ToyDs([60])
    item = ds.item(ds.ids[0])
    model = Toy(seed=3).eval()
    dev = torch.device("cpu")
    gr = groups()
    x = pmod.group_arrays(item, gr)
    assert x["operational"].shape == (60, 5) and x["monitoring"].shape == (60, 16) and x["mixed"].shape == (60, 2)
    lf = pmod.ig_logit_fn(model, item, gr, dev)
    pts = {g: torch.as_tensor(np.stack([a, 0.5 * a, 0.0 * a]), dtype=torch.float32) for g, a in x.items()}
    out3 = lf(pts).detach()
    for i in range(3):
        one = lf({g: v[i : i + 1] for g, v in pts.items()}).detach()
        assert float(one[0]) == pytest.approx(float(out3[i]), abs=1e-5)
    # the logit at x equals forward_all's logit of the same flight
    ref = pmod.forward_all(model, ds, gr, dev, batch_size=1)["logit"][0]
    assert float(out3[0]) == pytest.approx(float(ref), abs=1e-5)
    # completeness through the torch adapter, 32 steps, chunk 4
    fb = at.torch_fn_batch(lf, device="cpu", dtype=torch.float32)
    res = at.integrated_gradients_batched(fb, x, 32, chunk=4)
    assert at.completeness_ok(res, 0.05), res["rel_error"]
    chunk1 = at.integrated_gradients_batched(fb, x, 32, chunk=1)
    assert chunk1["sum_attr"] == pytest.approx(res["sum_attr"], abs=1e-4)
    assert 0.0 <= at.monitoring_share(res["attr"]) <= 1.0


def test_masks_stay_fixed_in_integrated_gradients():
    """A channel value that is missing (mask True) still gets attribution only through its value; the masks are not interpolated."""
    ds = ToyDs([25])
    item = ds.item(ds.ids[0])
    model = Toy(seed=5).eval()
    gr = groups()
    lf = pmod.ig_logit_fn(model, item, gr, torch.device("cpu"))
    x = pmod.group_arrays(item, gr)
    base = {g: np.zeros_like(a) for g, a in x.items()}
    fb = at.torch_fn_batch(lf, device="cpu", dtype=torch.float32)
    l, _ = fb({g: np.stack([a, b]) for (g, a), b in zip(x.items(), base.values())})
    # the baseline logit is the model on zeros with the item's own masks, not with masks of zero
    inp_zero_masks = {f"x_{g}": torch.zeros(1, 25, len(ix)) for g, ix in gr.items()}
    inp_zero_masks.update({f"m_{g}": torch.zeros(1, 25, len(ix), dtype=torch.bool) for g, ix in gr.items()})
    inp_zero_masks.update(phase=torch.zeros(1, 25, dtype=torch.long), length_mask=torch.ones(1, 25, dtype=torch.bool), length=torch.tensor([25]))
    other = float(model(inp_zero_masks)["binary_logit"].detach())
    assert float(l[1]) != pytest.approx(other, abs=1e-6)


# ------------------------------------------------------------------------------------------------ the OOF reproduction check
def _saved(n=300, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.5).astype(int)
    p = np.clip(0.5 + 0.25 * (2 * y - 1) * rng.random(n) + 0.15 * rng.normal(size=n), 0.01, 0.99)
    return y, p


def test_reproduction_check_passes_when_equal_and_fails_when_not():
    from audit import p8_metrics as pm

    y, p = _saved()
    saved = {"prob": p.astype(np.float32), "master_index": np.arange(y.size)}
    rec = {"auroc": pm.auroc(y, p), "balanced_accuracy": pm.balanced_accuracy(y, p)}
    ok = oof.reproduction_check(y, p.astype(np.float32), saved, rec)
    assert ok["ok"] and ok["auroc_diff"] < 1e-6 and ok["n_flips_at_0_5"] == 0
    # small bf16-like noise: still ok
    q = np.clip(p + np.random.default_rng(1).normal(scale=0.0005, size=p.size), 0, 1)
    assert oof.reproduction_check(y, q, saved, rec)["ok"]
    # a different model: not ok
    bad = np.random.default_rng(2).random(p.size)
    assert not oof.reproduction_check(y, bad, saved, rec)["ok"]
    # a recorded AUROC that does not match: not ok
    assert not oof.reproduction_check(y, p, saved, {"auroc": rec["auroc"] + 0.01, "balanced_accuracy": rec["balanced_accuracy"]})["ok"]
    with pytest.raises(ValueError):
        oof.reproduction_check(y[:-1], p[:-1], saved, rec)


def test_fold_record_and_build_record():
    from audit import p8_metrics as pm

    y, p = _saved(120, 3)
    n = y.size
    ids = list(range(500, 500 + n))
    f = {"R": np.random.default_rng(0).normal(size=(n, 8)).astype(np.float32), "prob": p.astype(np.float32), "prob_bf16": p.astype(np.float32),
         "y_binary": y, "master_index": np.array(ids)}
    saved = {"prob": p.astype(np.float32), "master_index": np.array(ids)}
    rec = {"auroc": pm.auroc(y, p), "balanced_accuracy": pm.balanced_accuracy(y, p)}
    r = oof.fold_record(0, f, "runs/A_dev0_s0", saved, rec, ids)
    assert r["ok"] and r["ids_equal_val_part_and_saved"] and r["R_all_finite"] and len(r["sha256_R"]) == 64
    r_bad = oof.fold_record(0, f, "runs/A_dev0_s0", saved, rec, ids[::-1])
    assert not r_bad["ok"]
    f2 = dict(f, R=np.full((n, 8), np.nan, dtype=np.float32))
    assert not oof.fold_record(0, f2, "runs/A_dev0_s0", saved, rec, ids)["ok"]
    out = oof.build_record([r], {"model": "A1x_d64_m1"})
    assert out["ok"] and out["schema"] == "p8_oof/1" and out["n_flights"] == n
    assert not oof.build_record([r, r_bad], {"model": "x"})["ok"]


# ------------------------------------------------------------------------------------------------ the G8.4 chain
def test_g84_driver_with_the_stand_in_model():
    """The same chain as gate_g84 (ig_logit_fn -> torch_fn_batch -> batched IG -> inequality) on the stand-in model of test_p8a_model."""
    from audit import p8_checks as ck
    from audit import p8_model as m

    ds = ToyDs([50, 80, 33, 45])
    model = Toy(seed=2).eval()
    gr = groups()
    dev = torch.device("cpu")

    def ig_one(item, steps):
        x = m.group_arrays(item, gr)
        fb = at.torch_fn_batch(m.ig_logit_fn(model, item, gr, dev), device=dev, dtype=torch.float32)
        return at.integrated_gradients_batched(fb, x, steps, chunk=4)

    rows, ok = ck.run_ig_flights(ds.item, ds.ids, ig_one, 32, 0.05)
    assert ok, [r["rel_error"] for r in rows]
    assert all(0.0 <= r["m"] <= 1.0 for r in rows) and [r["T"] for r in rows] == [50, 80, 33, 45]


def test_g84_chain_with_gauss_legendre_and_the_reference_for_m():
    """DEC-60: the gate chain with the rule of audit.p8_constants.ig_settings(), and the extra record on m (midpoint, 512 steps)."""
    from audit import p8_checks as ck
    from audit import p8_constants as pc
    from audit import p8_model as m

    rule, nodes = pc.ig_settings()
    ds = ToyDs([50, 80, 33])
    model = Toy(seed=6).eval()
    gr = groups()
    dev = torch.device("cpu")

    def make(rule_):
        def ig_one(item, steps):
            x = m.group_arrays(item, gr)
            fb = at.torch_fn_batch(m.ig_logit_fn(model, item, gr, dev), device=dev, dtype=torch.float32)
            return at.integrated_gradients_batched(fb, x, steps, chunk=4, rule=rule_)

        return ig_one

    rows, ok = ck.run_ig_flights(ds.item, ds.ids, make(rule), nodes, 0.05)
    assert ok, [r["rel_error"] for r in rows]
    ref = ck.m_reference_rows(ds.item, ds.ids, make("midpoint"), ck.M_REF_STEPS, rows)
    assert len(ref) == 3 and all(r["abs_diff"] < 0.02 for r in ref)
