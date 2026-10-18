"""P4B. Tests of models/swa.py and of the A2 model (A1 + sliding-window attention). CPU, 'ref' mixer."""
import math

import numpy as np
import pytest
import torch

from models import fleetstate as fs
from models import registry
from models.swa import SlidingWindowAttention
from tests.p3_synth import GROUP_SIZES, SynthDS, make_groups
from tests.test_p3_models import SIZES, make_inputs
from tests.test_p4a_fleetstate import randomize, small
from train import p4_checks as chk


def layer(d=32, heads=4, w=8, seed=0, scale=4.0):
    torch.manual_seed(seed)
    m = SlidingWindowAttention(d, heads, w).eval()
    with torch.no_grad():
        m.qkv.weight.mul_(scale)  # a peaky attention. A wrong window shows.
    return randomize(m, seed=seed + 1, scale=0.2)


def run_step(m, x):
    st = m.init_state(x.shape[0])
    ys = []
    for t in range(x.shape[1]):
        y, st = m.step(x[:, t], st)
        ys.append(y)
    return torch.stack(ys, 1), st


# ---------------------------------------------------------------------------------------------- the layer
@pytest.mark.parametrize("w,t", [(8, 24), (8, 1), (8, 5), (8, 8), (8, 9), (8, 31), (1, 6), (5, 17), (16, 100)])
def test_banded_parallel_equals_the_dense_reference(w, t, rel_err):
    m = layer(w=w)
    x = torch.randn(2, t, 32)
    with torch.no_grad():
        assert rel_err(m(x), m.forward_dense(x)) <= 1e-5


def test_dense_reference_uses_exactly_the_last_W_steps():
    """The reference is a separate implementation. Check it by hand on one step."""
    m = layer(w=4)
    x = torch.randn(1, 10, 32)
    t = 7
    with torch.no_grad():
        q, k, v = (m._split(a) for a in m._project(x))
        sc = (q[:, :, t : t + 1] @ k[:, :, t - 3 : t + 1].transpose(-1, -2)) / math.sqrt(m.head_dim)
        o = torch.softmax(sc, -1) @ v[:, :, t - 3 : t + 1]
        want = x[:, t] + m.out_proj(o.transpose(1, 2).reshape(1, 32))
        assert torch.allclose(m.forward_dense(x)[:, t], want, atol=1e-5)
        assert torch.allclose(m(x)[:, t], want, atol=1e-5)


@pytest.mark.parametrize("w", [4, 8, 16])
def test_g4b1_parallel_equals_step_on_length_3W(w, rel_err, constants):
    tol = constants["TOL_REL_EQUIV"]
    m = layer(w=w)
    x = torch.randn(3, 3 * w, 32)
    with torch.no_grad():
        par = m(x)
        stp, _ = run_step(m, x)
    assert rel_err(stp, par) <= tol and rel_err(stp - x, par - x) <= tol


def test_g4b1_check_function_passes_and_is_not_vacuous(constants):
    m = layer(w=8)
    r = chk.check_g4b1(m, constants["TOL_REL_EQUIV"])
    assert r["pass"] and r["length"] == 24 and r["rel_err_attention_branch"] <= 1e-3
    # the attention branch is a real part of the output
    x = torch.randn(2, 24, 32)
    with torch.no_grad():
        assert (m(x) - x).abs().max() > 0.05


def test_g4b1_the_check_can_fail():
    """Break the step path. A ring buffer that is one slot too short must be seen."""
    m = layer(w=8)
    narrow = SlidingWindowAttention(32, 4, 7).eval()
    narrow.load_state_dict(m.state_dict())
    m.step, m.init_state = narrow.step, narrow.init_state
    assert not chk.check_g4b1(m, 1e-3)["pass"]


def test_ring_buffer_state_has_the_documented_shape_and_wraps():
    m = layer(w=4)
    st = m.init_state(3)
    assert st["k"].shape == (3, 4, 32) and st["v"].shape == (3, 4, 32) and st["ptr"].tolist() == [0, 0, 0] and st["n"].tolist() == [0, 0, 0]
    assert float(st["k"].abs().sum()) == 0.0 and m.state_floats() == 2 * 4 * 32
    x = torch.randn(3, 11, 32)
    st = m.init_state(3)
    with torch.no_grad():
        for t in range(11):
            _, st = m.step(x[:, t], st)
            assert st["ptr"].tolist() == [(t + 1) % 4] * 3 and st["n"].tolist() == [min(t + 1, 4)] * 3


def test_state_size_does_not_depend_on_the_flight_length():
    m = layer(w=4)
    sizes = []
    for t in (3, 40, 200):
        _, st = run_step(m, torch.randn(1, t, 32))
        sizes.append(sum(v.numel() * v.element_size() for v in st.values()))
    assert len(set(sizes)) == 1


def test_step_does_not_change_its_input_state():
    m = layer(w=4)
    _, st = run_step(m, torch.randn(2, 9, 32))
    before = {k: v.clone() for k, v in st.items()}
    with torch.no_grad():
        m.step(torch.randn(2, 32), st)
    assert all(torch.equal(st[k], before[k]) for k in st)


def test_two_streams_in_one_batch_do_not_mix(rel_err):
    m = layer(w=4)
    x = torch.randn(2, 13, 32)
    with torch.no_grad():
        both, _ = run_step(m, x)
        for i in range(2):
            one, _ = run_step(m, x[i : i + 1])
            assert rel_err(one[0], both[i]) <= 1e-6


def test_the_layer_is_causal():
    m = layer(w=6)
    x = torch.randn(1, 20, 32)
    alt = x.clone()
    alt[:, 12:] += 5.0
    with torch.no_grad():
        a, b = m(x), m(alt)
    assert torch.equal(a[:, :12], b[:, :12]) and not torch.allclose(a[:, 12:], b[:, 12:])


# ---------------------------------------------------------------------------------------------- G4B.2
def test_g4b2_locality_parallel_and_step():
    m = layer(w=8)
    r = chk.check_g4b2(m)
    assert r["pass"]
    assert r["max_diff_at_t_ge_p_plus_W_parallel"] <= 1e-6 and r["max_diff_at_t_ge_p_plus_W_step"] <= 1e-6
    assert r["control_max_diff_inside_window_parallel"] > 1e-6 and r["control_max_diff_inside_window_step"] > 1e-6


def test_g4b2_exact_boundary():
    """Step p+W-1 still sees step p. Step p+W does not."""
    w, p = 8, 3
    m = layer(w=w)
    x = torch.randn(1, 30, 32)
    alt = x.clone()
    alt[:, p] += 10.0
    with torch.no_grad():
        a, b = m(x), m(alt)
    d = (a - b).abs().amax(dim=(0, 2))
    assert d[p + w - 1] > 1e-4 and d[p + w] == 0.0


def test_g4b2_the_check_can_fail():
    """A window that is one step too long breaks locality. The check must see it."""
    m = layer(w=8)
    wide = SlidingWindowAttention(32, 4, 9).eval()
    wide.load_state_dict(m.state_dict())
    m.forward = wide.forward  # parallel mode now looks one step further back than W
    assert not chk.check_g4b2(m)["pass"]


def test_g4b2_the_step_path_check_can_fail():
    m = layer(w=8)
    wide = SlidingWindowAttention(32, 4, 9).eval()
    wide.load_state_dict(m.state_dict())
    m.step, m.init_state = wide.step, wide.init_state  # the step path has a ring of 9 slots
    r = chk.check_g4b2(m)
    assert not r["pass"] and r["max_diff_at_t_ge_p_plus_W_step"] > 1e-6


def test_bad_arguments():
    with pytest.raises(ValueError):
        SlidingWindowAttention(30, 4, 8)
    with pytest.raises(ValueError):
        SlidingWindowAttention(32, 4, 0)


# ---------------------------------------------------------------------------------------------- A2
def a2(w=6, after=(2, 4), d=32, seed=0):
    torch.manual_seed(seed)
    return fs.FleetState(SIZES, d_model=d, backend="ref", swa_after=after, swa_window=w, swa_heads=4, name="A2").eval()


def test_A1_is_unchanged_by_the_swa_option():
    m = small()
    assert len(m.swa_layers) == 0 and not any("swa" in k for k in m.state_dict()) and m.config["swa"] is False
    st = m.init_state(2)
    assert st["swa"] == []


def test_A2_has_swa_after_health_blocks_2_and_4():
    m = a2()
    assert [a for a in m.config["swa_after"]] == [2, 4] and len(m.swa_layers) == 2 and m.config["swa"] is True and m.config["model"] == "A2"
    order = []
    for i, blk in enumerate(m.health_blocks, 1):
        order.append(("block", i))
        if i in m._swa_at:
            order.append(("swa", i))
    assert order == [("block", 1), ("block", 2), ("swa", 2), ("block", 3), ("block", 4), ("swa", 4)]


def test_the_swa_layers_sit_in_the_health_stack_not_the_context_stack():
    m = randomize(a2())
    inp = make_inputs([14, 9])
    ctx_seen = []
    hook = m.ctx_norm.register_forward_hook(lambda mod, i, o: ctx_seen.append(o))
    with torch.no_grad():
        m(inp)
    hook.remove()
    assert len(ctx_seen) == 1
    assert not any(isinstance(b, SlidingWindowAttention) for b in m.ctx_blocks)


def test_bad_swa_positions():
    for bad in ((0,), (5,), (2, 2)):
        with pytest.raises(ValueError):
            fs.FleetState(SIZES, d_model=32, backend="ref", swa_after=bad)


def test_swa_changes_the_output():
    m = randomize(a2())
    inp = make_inputs([20])
    with torch.no_grad():
        base = m(inp)["R"].clone()
        m.swa_layers[0].out_proj.weight.add_(0.5)
        assert not torch.allclose(base, m(inp)["R"])


@pytest.mark.parametrize("w,lengths", [(6, [20, 7, 13]), (4, [18]), (8, [9, 30])])
def test_g4b3_full_model_parallel_equals_step_with_swa(w, lengths, rel_err, constants):
    tol = constants["TOL_REL_EQUIV"]
    m = randomize(a2(w=w))
    inp = make_inputs(lengths)
    with torch.no_grad():
        h_par, _ = m.encode(inp)
        out_par = m(inp)
        h_str, out_str = m.run_stream(inp)
    for i, n in enumerate(lengths):
        assert rel_err(h_str[i, :n], h_par[i, :n]) <= tol
    for k in ("R", "binary_logit", "issue_logits"):
        assert rel_err(out_str[k], out_par[k]) <= tol


def test_g4b3_the_check_can_fail_when_the_swa_step_is_wrong(rel_err):
    m = randomize(a2(w=4))
    inp = make_inputs([16, 16])
    with torch.no_grad():
        h_par, _ = m.encode(inp)
        m.swa_layers[1].qkv.weight.mul_(3.0)
        h_str, _ = m.run_stream(inp)
    assert rel_err(h_str, h_par) > 1e-3


def test_g4b3_uses_the_same_check_function_as_g4a3(constants):
    m = randomize(a2(w=5))
    flights = [make_inputs([17]), make_inputs([11])]
    r = chk.check_g4a3(m, flights, constants["TOL_REL_EQUIV"], label="G4B.3")
    assert r["pass"] and r["n_flights"] == 2


def test_stream_state_has_swa_ring_buffers_of_bounded_size():
    m = randomize(a2(w=4))
    sizes = []
    for n in (6, 30, 90):
        inp = make_inputs([n])
        st = m.init_state(1)
        with torch.no_grad():
            for t in range(n):
                row = {k: v[:, t] for k, v in inp.items() if k.startswith(("x_", "m_"))}
                _, st = m.step(row, st)
        sizes.append(sum(v.numel() * v.element_size() for s in st["swa"] for v in s.values()))
    assert len(set(sizes)) == 1 and sizes[0] > 0


def test_g4a1_routing_still_holds_with_swa():
    m = randomize(a2())
    r = chk.check_g4a1(m, make_inputs([14, 9, 11]))
    assert r["pass"]


def test_registry_has_A2():
    names = registry.model_names()
    assert {"A0", "A1", "A2", "InceptionTime"} <= set(names)
    m = registry.build_model("A2", dict(SIZES), backend="ref")
    assert m.config["swa_after"] == [2, 4] and m.config["swa_window"] == 128 and m.config["swa_heads"] == 4 and m.d_model == 64
    a1 = registry.build_model("A1", dict(SIZES), backend="ref")
    assert m.n_params > a1.n_params
    # A2 contains A1: the same parameter names, in the same shapes
    a1_state = a1.state_dict()
    assert all(k in m.state_dict() and m.state_dict()[k].shape == v.shape for k, v in a1_state.items())


def test_A2_trains_with_train_ngafid_and_the_loss_goes_down(tmp_path):
    from train import train_ngafid as tt

    torch.manual_seed(0)
    model = registry.build_model("A2", dict(GROUP_SIZES), backend="ref")
    cfg = tt.FitConfig(lr=3e-3, batch_size=16, seed=0, max_epochs=100, patience=5, precision="fp32", max_steps=60)
    res = tt.fit(model, SynthDS(n=64), None, make_groups(), cfg, tmp_path / "a2", device="cpu")
    losses = res["step_losses"]
    assert res["steps"] == 60 and all(math.isfinite(v) for v in losses)
    assert np.mean(losses[-10:]) < np.mean(losses[:10])


# ---------------------------------------------------------------------------------------------- precision and GPU
def test_bf16_autocast_forward_and_backward_work_and_stay_close():
    m = layer(w=8)
    x = torch.randn(2, 30, 32, requires_grad=True)
    ref = m(x)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        y = m(x)
    assert torch.isfinite(y.float()).all()
    assert (y.float() - ref).abs().max() / (ref.abs().max() + 1e-8) < 0.05
    y.float().sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())


def test_every_parameter_of_the_layer_gets_a_gradient():
    m = layer(w=8)
    m.train()
    m(torch.randn(2, 20, 32)).sum().backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in m.parameters())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (laptop only)")
def test_g4b1_on_the_gpu(rel_err, constants):  # pragma: no cover. Laptop only.
    m = layer(w=16).cuda()
    x = torch.randn(2, 48, 32, device="cuda")
    with torch.no_grad():
        par = m(x)
        stp, _ = run_step(m, x)
    assert rel_err(stp, par) <= constants["TOL_REL_EQUIV"] and rel_err(par, m.forward_dense(x)) <= 1e-4


# ---------------------------------------------------------------------------------------------- memory: chunks and checkpointing
def _grads(m, x):
    m.zero_grad()
    x = x.clone().requires_grad_(True)
    y = m(x)
    (y * torch.linspace(0.5, 1.5, y.numel()).view_as(y)).sum().backward()
    return y.detach(), x.grad.detach(), [p.grad.detach().clone() for p in m.parameters()]


@pytest.mark.parametrize("chunk", [1, 2, 3, 100])
@pytest.mark.parametrize("ckpt", [True, False])
def test_chunks_and_checkpointing_do_not_change_values_or_gradients(chunk, ckpt, rel_err):
    base = layer(w=8)
    base.train()
    base.checkpointing = False
    base.chunk_blocks = 1000  # one chunk, no checkpoint: the plain computation
    x = torch.randn(2, 61, 32)
    y0, gx0, gp0 = _grads(base, x)
    base.checkpointing, base.chunk_blocks = ckpt, chunk
    y1, gx1, gp1 = _grads(base, x)
    assert torch.equal(y0, y1) or rel_err(y1, y0) <= 1e-6
    assert rel_err(gx1, gx0) <= 1e-5
    assert all(rel_err(a, b) <= 1e-5 for a, b in zip(gp1, gp0))


def test_checkpointing_is_used_in_training_and_not_in_eval_or_no_grad(monkeypatch):
    import models.swa as swa_mod

    calls = []
    real = swa_mod.checkpoint
    monkeypatch.setattr(swa_mod, "checkpoint", lambda f, *a, **k: (calls.append(f.__name__), real(f, *a, **k))[1])
    m = layer(w=8)
    x = torch.randn(1, 40, 32, requires_grad=True)
    m.train()
    m(x)
    assert "_forward" in calls and "_attend" in calls
    calls.clear()
    with torch.no_grad():
        m(x)
    m.eval()
    m(x.detach())
    assert calls == []


def test_chunked_parallel_still_equals_dense_and_step(rel_err):
    m = layer(w=8)
    m.chunk_blocks = 2
    x = torch.randn(2, 8 * 7 + 3, 32)
    with torch.no_grad():
        par = m(x)
        stp, _ = run_step(m, x)
    assert rel_err(par, m.forward_dense(x)) <= 1e-5 and rel_err(stp, par) <= 1e-3


def test_a_model_with_swa_trains_with_checkpointing_and_the_grads_match_the_plain_computation(rel_err):
    inp = make_inputs([30, 22])
    grads = []
    for ck in (False, True):
        m = a2(w=4)
        m.train()
        for l in m.swa_layers:
            l.checkpointing = ck
        m.zero_grad()
        out = m(inp)
        (out["binary_logit"].sum() + out["issue_logits"].sum()).backward()
        grads.append([p.grad.clone() for p in m.parameters() if p.grad is not None])
    assert len(grads[0]) == len(grads[1]) and all(rel_err(a, b) <= 1e-5 for a, b in zip(*grads))
