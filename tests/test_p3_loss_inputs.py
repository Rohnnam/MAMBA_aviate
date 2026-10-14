"""P3.4 (loss) and P3.5 (inputs)."""
import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from data.datasets import GROUP_ORDER, collate_ngafid
from tests.p3_synth import GROUP_SIZES, SynthDS, make_groups
from train import inputs as tin
from train import losses as tl


def out_of(bl, il):
    return {"binary_logit": torch.tensor(bl, dtype=torch.float32), "issue_logits": torch.tensor(il, dtype=torch.float32)}


# ---------------------------------------------------------------------------------------------- P3.4
def test_loss_hand_value():
    il = torch.zeros(4, 19)
    il[0, 1] = 3.0
    out = {"binary_logit": torch.tensor([0.0, 2.0, -1.0, 0.5]), "issue_logits": il}
    yb = torch.tensor([1, 1, 0, 0])
    yc = torch.tensor([2, 7, 0, 0])
    total, parts = tl.fleet_loss(out, yb, yc)
    bce = F.binary_cross_entropy_with_logits(out["binary_logit"], yb.float())
    ce = (F.cross_entropy(il[0:1], torch.tensor([1])) + F.cross_entropy(il[1:2], torch.tensor([6]))) / 2
    assert float(total) == pytest.approx(float(bce + ce), rel=1e-6)
    assert float(parts["bce"]) == pytest.approx(float(bce)) and float(parts["ce"]) == pytest.approx(float(ce))
    assert parts["n_before"] == 2


def test_weights_scale_the_terms():
    out = out_of([0.3, -0.2], torch.randn(2, 19).tolist())
    yb, yc = torch.tensor([1, 0]), torch.tensor([4, 0])
    _, p = tl.fleet_loss(out, yb, yc)
    t, _ = tl.fleet_loss(out, yb, yc, w_binary=2.0, w_issue=0.5)
    assert float(t) == pytest.approx(2.0 * float(p["bce"]) + 0.5 * float(p["ce"]), rel=1e-6)


def test_after_flights_do_not_touch_the_issue_term():
    il = torch.randn(4, 19, requires_grad=True)
    out = {"binary_logit": torch.zeros(4, requires_grad=True), "issue_logits": il}
    yb, yc = torch.tensor([1, 0, 1, 0]), torch.tensor([3, 0, 9, 0])
    total, _ = tl.fleet_loss(out, yb, yc)
    total.backward()
    assert il.grad[1].abs().sum() == 0 and il.grad[3].abs().sum() == 0  # after-flights
    assert il.grad[0].abs().sum() > 0 and il.grad[2].abs().sum() > 0


def test_issue_index_is_class_minus_one():
    il = torch.full((1, 19), -10.0)
    il[0, 5] = 10.0  # index 5 = class 6
    out = {"binary_logit": torch.zeros(1), "issue_logits": il}
    _, p6 = tl.fleet_loss(out, torch.tensor([1]), torch.tensor([6]))
    _, p5 = tl.fleet_loss(out, torch.tensor([1]), torch.tensor([5]))
    assert float(p6["ce"]) < 1e-3 and float(p5["ce"]) > 10


def test_batch_without_before_flights_is_finite():
    il = torch.randn(3, 19, requires_grad=True)
    out = {"binary_logit": torch.zeros(3, requires_grad=True), "issue_logits": il}
    total, p = tl.fleet_loss(out, torch.zeros(3, dtype=torch.long), torch.zeros(3, dtype=torch.long))
    total.backward()
    assert math.isfinite(float(total.detach())) and float(p["ce"]) == 0.0 and p["n_before"] == 0


def test_model_without_issue_head():
    out = {"binary_logit": torch.zeros(2)}
    total, p = tl.fleet_loss(out, torch.tensor([1, 0]), torch.tensor([3, 0]))
    assert float(total) == pytest.approx(math.log(2)) and float(p["ce"]) == 0.0


def test_loss_runs_in_float32_under_bf16():
    out = {"binary_logit": torch.zeros(2, dtype=torch.bfloat16), "issue_logits": torch.zeros(2, 19, dtype=torch.bfloat16)}
    total, _ = tl.fleet_loss(out, torch.tensor([1, 0]), torch.tensor([2, 0]))
    assert total.dtype == torch.float32


@pytest.mark.parametrize("yb,yc", [([2, 0], [1, 0]), ([1, 0], [0, 0]), ([1, 0], [20, 0]), ([1, 0], [3, 4])])
def test_bad_labels_stop(yb, yc):
    out = out_of([0.0, 0.0], torch.zeros(2, 19).tolist())
    with pytest.raises(ValueError):
        tl.fleet_loss(out, torch.tensor(yb), torch.tensor(yc))


# ---------------------------------------------------------------------------------------------- P3.5
def batch_of(n=6):
    ds = SynthDS(n=n)
    return collate_ngafid([ds[i] for i in range(n)])


def test_inputs_have_every_key_and_the_right_shapes():
    b = batch_of()
    inp = tin.make_inputs(b, make_groups())
    assert sorted(inp) == sorted(tin.input_keys())
    t = b["x"].shape[1]
    for g in GROUP_ORDER:
        assert inp[f"x_{g}"].shape == (6, t, GROUP_SIZES[g]) and inp[f"x_{g}"].dtype == torch.float32
        assert inp[f"m_{g}"].shape == (6, t, GROUP_SIZES[g]) and inp[f"m_{g}"].dtype == torch.bool
    assert inp["phase"].shape == (6, t) and inp["length_mask"].dtype == torch.bool and inp["length"].shape == (6,)


def test_inputs_cover_every_channel_once_and_keep_the_values():
    b = batch_of()
    inp = tin.make_inputs(b, make_groups())
    x = torch.cat([inp[f"x_{g}"] for g in GROUP_ORDER], dim=2)
    m = torch.cat([inp[f"m_{g}"] for g in GROUP_ORDER], dim=2)
    assert torch.equal(x, b["x"]) and torch.equal(m, b["miss"])  # the groups are in channel order here
    assert not torch.isnan(x).any()
    assert torch.equal(inp["phase"], b["phase"]) and torch.equal(inp["length"], b["length"]) and torch.equal(inp["length_mask"], b["length_mask"])


def test_padding_is_marked_only_by_length_mask():
    b = batch_of()
    inp = tin.make_inputs(b, make_groups())
    pad = ~inp["length_mask"]
    assert pad.any()
    assert (inp["x_monitoring"][pad] == 0).all() and not inp["m_monitoring"][pad].any()
    assert torch.equal(inp["length_mask"].sum(1), inp["length"])


def test_targets_are_not_inputs():
    inp = tin.make_inputs(batch_of(), make_groups())
    assert not any(k.startswith("y_") for k in inp)
    yb, yc = tin.make_targets(batch_of())
    assert yb.shape == (6,) and yc.shape == (6,)
