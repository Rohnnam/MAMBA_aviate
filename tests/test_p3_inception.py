"""P3.9. The InceptionTime baseline (tsai defaults) with the padding handling of models/inception_baseline.py."""
import pytest
import torch

pytest.importorskip("tsai")
from data.datasets import collate_ngafid
from models import registry
from models.inception_baseline import InceptionTimeBaseline, MaskedBatchNorm1d, swap_batchnorm
from tests.p3_synth import GROUP_SIZES, SynthDS, make_groups
from tests.p3_synth import SynthDS as _DS  # noqa: F401
from train.inputs import make_inputs
from train.losses import fleet_loss


def inputs_of(ds, idx):
    return make_inputs(collate_ngafid([ds[i] for i in idx]), make_groups())


def model(seed=0):
    torch.manual_seed(seed)
    return InceptionTimeBaseline(GROUP_SIZES)


def test_registry_builds_it_and_output_is_binary_only():
    assert "InceptionTime" in registry.model_names()
    m = registry.build_model("InceptionTime", dict(GROUP_SIZES))
    assert isinstance(m, InceptionTimeBaseline)
    out = m(inputs_of(SynthDS(n=6), range(6)))
    assert out["binary_logit"].shape == (6,) and "issue_logits" not in out and out["R"].shape == (6, 128)


def test_it_is_the_tsai_network_with_default_values():
    from tsai.models.InceptionTime import InceptionTime

    m = model()
    ref = InceptionTime(2 * sum(GROUP_SIZES.values()), 1)
    assert m.n_params == sum(p.numel() for p in ref.parameters())
    assert set(m.net.state_dict()) == set(ref.state_dict())  # the same parameter names
    assert m.net.inceptionblock.depth == 6 and m.net.fc.in_features == 128


def test_every_batchnorm_is_masked_and_keeps_its_weights():
    from tsai.models.InceptionTime import InceptionTime

    torch.manual_seed(0)
    ref = InceptionTime(18, 1)
    sd = {k: v.clone() for k, v in ref.state_dict().items()}
    new = swap_batchnorm(ref)
    assert len(new) == 8 and not [x for x in ref.modules() if type(x) is torch.nn.BatchNorm1d]
    for k, v in ref.state_dict().items():
        assert torch.equal(v, sd[k])


def test_masked_bn_equals_batchnorm_when_nothing_is_padded():
    torch.manual_seed(0)
    x = torch.randn(4, 6, 50) * 3 + 2
    a = torch.nn.BatchNorm1d(6)
    b = MaskedBatchNorm1d(6)
    b.load_state_dict(a.state_dict())
    b.mask = torch.ones(4, 1, 50)
    a.train(), b.train()
    assert torch.allclose(a(x), b(x), atol=1e-5)
    assert torch.allclose(a.running_mean, b.running_mean, atol=1e-6) and torch.allclose(a.running_var, b.running_var, atol=1e-5)


def test_masked_bn_statistics_ignore_padding():
    torch.manual_seed(0)
    x = torch.randn(3, 5, 40)
    lengths = torch.tensor([40, 25, 10])
    mask = (torch.arange(40)[None, :] < lengths[:, None]).float().unsqueeze(1)
    xp = x * mask + (1 - mask) * 1000.0  # garbage in the padding
    b = MaskedBatchNorm1d(5)
    b.mask = mask
    b.train()
    y = b(xp)
    valid = torch.cat([x[i, :, : lengths[i]] for i in range(3)], dim=1)  # (5, N)
    want_mean, want_var = valid.mean(1), valid.var(1, unbiased=False)
    assert torch.allclose(b.running_mean, 0.1 * want_mean, atol=1e-5)
    yv = torch.cat([y[i, :, : lengths[i]] for i in range(3)], dim=1)
    assert torch.allclose(yv.mean(1), torch.zeros(5), atol=1e-4) and torch.allclose(yv.var(1, unbiased=False), want_var / (want_var + b.eps), atol=1e-4)


def test_eval_output_does_not_depend_on_padding():
    ds = SynthDS(n=8)
    m = model().eval()
    i = min(range(8), key=lambda k: len(ds[k]["x"]))  # the shortest flight: the most padding in the batch
    alone = m(inputs_of(ds, [i]))
    batch = m(inputs_of(ds, range(8)))
    # The max-pool of the last valid step reads the padding. The R values agree to a small tolerance.
    assert torch.allclose(alone["R"][0], batch["R"][i], atol=2e-3)


def test_garbage_in_the_padding_has_no_effect_in_eval():
    ds = SynthDS(n=6)
    m = model().eval()
    inp = inputs_of(ds, range(6))
    base = m(inp)["R"]
    pad = ~inp["length_mask"]
    alt = dict(inp)
    for g in GROUP_SIZES:
        v = inp[f"x_{g}"].clone()
        v[pad] = 50.0
        alt[f"x_{g}"] = v
    assert torch.allclose(m(alt)["R"], base, atol=1e-5)


def test_train_mode_batch_statistics_use_valid_steps_only():
    ds = SynthDS(n=8)
    m = model().train()
    inp = inputs_of(ds, range(8))
    base = m(inp)["R"]
    m2 = model().train()
    alt = dict(inp)
    pad = ~inp["length_mask"]
    for g in GROUP_SIZES:
        v = inp[f"x_{g}"].clone()
        v[pad] = 50.0
        alt[f"x_{g}"] = v
    assert torch.allclose(m2(alt)["R"], base, atol=1e-4)


def test_it_trains_with_the_loss_and_bf16():
    ds = SynthDS(n=32)
    m = model()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    inp = inputs_of(ds, range(16))
    yb = torch.tensor([ds[i]["y_binary"] for i in range(16)])
    yc = torch.tensor([ds[i]["y_class"] for i in range(16)])
    first = None
    for _ in range(25):
        with torch.autocast("cpu", dtype=torch.bfloat16):
            out = m(inp)
        loss, parts = fleet_loss(out, yb, yc)
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = first if first is not None else float(loss)
    assert float(parts["ce"]) == 0.0 and float(loss) < 0.7 * first


def test_it_looks_at_the_missing_masks():
    ds = SynthDS(n=4)
    m = model().eval()
    inp = inputs_of(ds, range(4))
    alt = dict(inp)
    alt["m_monitoring"] = ~inp["m_monitoring"]
    assert not torch.allclose(m(inp)["binary_logit"], m(alt)["binary_logit"])


def test_it_does_not_read_phase():
    ds = SynthDS(n=4)
    m = model().eval()
    inp = inputs_of(ds, range(4))
    alt = dict(inp)
    alt["phase"] = (inp["phase"] + 1) % 6
    assert torch.equal(m(inp)["binary_logit"], m(alt)["binary_logit"])


def test_padded_steps_are_zero_between_all_modules():
    ds = SynthDS(n=6)
    m = model().eval()
    inp = inputs_of(ds, range(6))
    pad = ~inp["length_mask"]
    assert pad.any()
    seen = {}
    blk = m.net.inceptionblock
    hooks = [blk.inception[d].register_forward_pre_hook(lambda mod, args, d=d: seen.__setitem__(d, args[0].detach())) for d in range(blk.depth)]
    m(inp)
    for h in hooks:
        h.remove()
    assert sorted(seen) == list(range(6))
    for d, x in seen.items():
        assert (x.transpose(1, 2)[pad] == 0).all(), f"module {d} reads non-zero padded steps"
