"""P7.1, G7.1. The gradient reversal layer, the adversary and the adversary loss, on made-up numbers."""
import pytest
import torch

from audit import erasure


@pytest.mark.parametrize("lam", [0.0, 0.01, 0.3, 1.0, 3.0, 10.0])
def test_grad_reverse_is_identity_forward_and_minus_lambda_backward(lam):
    x = torch.randn(5, 7, dtype=torch.float64, requires_grad=True)
    w = torch.randn(7, 3, dtype=torch.float64)
    y = erasure.grad_reverse(x, lam)
    assert torch.equal(y, x)
    (y @ w).sum().backward()
    plain = x.detach().clone().requires_grad_(True)
    (plain @ w).sum().backward()
    assert torch.allclose(x.grad, -lam * plain.grad, rtol=1e-12, atol=0)


@pytest.mark.parametrize("lam", [-1.0, float("nan"), float("inf")])
def test_grad_reverse_refuses_a_bad_lambda(lam):
    with pytest.raises(ValueError):
        erasure.grad_reverse(torch.zeros(2, 2), lam)


def test_g71_passes_for_the_plan_lambdas():
    rec = erasure.check_g71()
    assert rec["pass"] is True
    lams = [r["lambda"] for r in rec["rows"]]
    assert lams == [0.0, 0.01, 0.1, 0.3, 1.0, 3.0, 10.0]
    assert all(r["abs_err_forward"] == 0.0 and r["abs_err_param_grad"] == 0.0 for r in rec["rows"])


def test_g71_sees_a_layer_with_the_wrong_scale(monkeypatch):
    def wrong_backward(ctx, grad):
        return -2.0 * ctx.lam * grad, None

    monkeypatch.setattr(erasure._GradReverse, "backward", staticmethod(wrong_backward))
    assert erasure.check_g71()["pass"] is False


def test_g71_sees_a_layer_that_does_not_reverse(monkeypatch):
    monkeypatch.setattr(erasure._GradReverse, "backward", staticmethod(lambda ctx, grad: (ctx.lam * grad, None)))
    assert erasure.check_g71()["pass"] is False


def test_adversary_shapes_and_two_layers():
    adv = erasure.Adversary(64, 6)
    assert [type(m).__name__ for m in adv.net] == ["Linear", "ReLU", "Linear"]
    assert adv.net[0].in_features == 64 and adv.net[0].out_features == 64 and adv.net[2].out_features == 6
    assert adv(torch.randn(4, 64), 1.0).shape == (4, 6)
    assert adv.n_params == 64 * 64 + 64 + 64 * 6 + 6


def test_adversary_runs_in_float32_inside_autocast():
    adv = erasure.Adversary(64, 6)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        out = adv(torch.randn(4, 64), 1.0)
    assert out.dtype == torch.float32


def test_lambda_zero_blocks_the_gradient_to_the_input_but_not_to_the_adversary():
    adv = erasure.Adversary(8, 3)
    x = torch.randn(6, 8, requires_grad=True)
    erasure.adversary_loss(adv(x, 0.0), torch.randn(6, 3)).backward()
    assert float(x.grad.abs().max()) == 0.0
    assert all(float(p.grad.abs().max()) > 0 for p in adv.parameters())


def test_adversary_loss_is_the_mean_squared_error():
    p = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    t = torch.tensor([[0.0, 2.0], [3.0, 2.0]])
    assert float(erasure.adversary_loss(p, t)) == pytest.approx((1 + 0 + 0 + 4) / 4)


def test_the_encoder_side_gradient_of_a_trained_adversary_pushes_the_loss_up():
    """The point of the layer: a step against the gradient that arrives at x makes the adversary loss LARGER."""
    torch.manual_seed(0)
    adv = erasure.Adversary(8, 3)
    x = torch.randn(32, 8, requires_grad=True)
    t = torch.randn(32, 3)
    before = erasure.adversary_loss(adv(x, 1.0), t)
    before.backward()
    with torch.no_grad():
        x2 = x - 0.05 * x.grad
    after = erasure.adversary_loss(adv(x2, 1.0), t)
    assert float(after.detach()) > float(before.detach())
