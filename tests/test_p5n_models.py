"""P5.10 and G5.4. The N-CMAPSS models (models/ncmapss_models.py) on synthetic data (CPU)."""
import numpy as np
import pytest
import torch

from data.datasets import collate_ncmapss
from models.fleetstate import FleetState
from models.registry import build_model, default_group_sizes
from models import ncmapss_models as nm
from tests.p5n_synth import XS_NAMES, make_world
from train.train_ncmapss import check_g54


def batch(b=3, t=9, seed=0):
    rng = np.random.default_rng(seed)
    items = [{"x": rng.normal(size=(t - i, 18)).astype(np.float32), "y": float(10 + i), "unit": 2, "cycle": 1 + i, "fc": 3, "hs": 1} for i in range(b)]
    return collate_ncmapss(items)


def test_inputs_have_the_keys_and_widths_of_the_plan():
    """P5.10 and G5.4: the context stack gets W (4 channels), the health stack gets X_s (14); nothing else."""
    b = batch()
    inp = nm.ncmapss_inputs(b)
    assert tuple(inp) == nm.INPUT_KEYS
    assert inp["x_operational"].shape[-1] == 4 and inp["x_monitoring"].shape[-1] == 14 and inp["x_mixed"].shape[-1] == 0
    assert torch.equal(torch.cat([inp["x_operational"], inp["x_monitoring"]], dim=-1), b["x"])
    for g in ("operational", "monitoring", "mixed"):
        assert not inp[f"m_{g}"].any()
    assert not any(k in inp for k in ("y", "unit", "cycle", "fc", "hs", "phase"))  # labels are not inputs


def test_inputs_refuse_a_wrong_width():
    with pytest.raises(ValueError):
        nm.ncmapss_inputs({"x": torch.zeros(2, 5, 4), "length_mask": torch.ones(2, 5, dtype=torch.bool), "length": torch.tensor([5, 5])})


def test_g54_the_model_file_has_no_theta_and_no_xv(tmp_path):
    store, _ = make_world(tmp_path)
    info = check_g54(store)
    assert info["n_w"] == 4 and info["n_x_s"] == 14 and info["theta_or_xv_channels"] == []
    for bad in ("HPT_eff_mod", "T40", "phi"):
        names = list(XS_NAMES)
        names[0] = bad
        s2, _ = make_world(tmp_path / bad, xs_names=names)
        with pytest.raises(AssertionError, match="G5.4"):
            check_g54(s2)
    s3, _ = make_world(tmp_path / "w5", w_names=["alt", "Mach", "TRA", "T2", "extra"], xs_names=XS_NAMES[:13])
    with pytest.raises(AssertionError, match="G5.4"):
        check_g54(s3)


def test_fstar_n_is_the_fstar_architecture():
    """Same class, same builder, same sizes as F* on NGAFID. Only the two input layers differ in width."""
    f = nm.load_fstar()
    m = nm.build_rul_model("fstar", 40.0, 20.0, backend="ref")
    ref = build_model(f["model"], default_group_sizes(), backend="ref")
    assert isinstance(m.backbone, FleetState)
    c, r = m.backbone.config, ref.config
    for k in ("model", "d_model", "l_c", "l_h", "d_state", "d_conv", "expand", "swa", "phase_delta", "ssm"):
        assert c[k] == r[k], k
    assert c["phase_delta"] is False and c["swa"] is False  # PLAN D19, DEC-46
    a, b = m.backbone.state_dict(), ref.state_dict()
    assert set(a) == set(b)
    diff = sorted(k for k in a if a[k].shape != b[k].shape)
    assert diff == ["ctx_in.weight", "health_in.weight"]
    assert m.backbone.ctx_in.in_features == 2 * 4  # W and its masks
    assert m.backbone.health_in.in_features == 2 * 14 + 64  # X_s and its masks, plus the projected context
    assert m.config["model"] == "F*-N"


def test_a0_n_is_the_a0_architecture_on_w_and_x_s():
    m = nm.build_rul_model("a0", 40.0, 20.0, backend="ref")
    ref = build_model("A0", default_group_sizes(), backend="ref")
    assert m.backbone.config["n_blocks"] == ref.config["n_blocks"] == 4 and m.backbone.config["d_model"] == 64
    assert m.backbone.in_proj.in_features == 2 * 18
    assert set(m.backbone.state_dict()) == set(ref.state_dict())


def test_the_head_and_the_scale():
    m = nm.build_rul_model("fstar", 40.0, 20.0, backend="ref")
    torch.nn.init.zeros_(m.rul_head.weight)
    torch.nn.init.zeros_(m.rul_head.bias)
    out = m(nm.ncmapss_inputs(batch()))
    assert out["rul"].shape == (3,) and out["rul"].dtype == torch.float32
    assert torch.allclose(out["rul"], torch.full((3,), 40.0))  # y_mean when the head is zero
    m.rul_head.bias.data.fill_(1.0)
    assert torch.allclose(m(nm.ncmapss_inputs(batch()))["rul"], torch.full((3,), 60.0))  # y_mean + y_std * 1
    names = {n for n, p in m.named_parameters() if not p.requires_grad}
    assert names == {"backbone.binary_head.weight", "backbone.binary_head.bias", "backbone.issue_head.weight", "backbone.issue_head.bias"}
    assert m.y_mean.requires_grad is False and "y_mean" in m.state_dict() and "y_std" in m.state_dict()


@pytest.mark.parametrize("kind", ["fstar", "a0"])
def test_every_trainable_parameter_gets_a_gradient_and_the_unused_heads_none(kind):
    m = nm.build_rul_model(kind, 40.0, 20.0, backend="ref")
    m(nm.ncmapss_inputs(batch()))["rul"].sum().backward()
    for n, p in m.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, n
        else:
            assert p.grad is None, n
    assert m.n_params == sum(p.numel() for p in m.parameters() if p.requires_grad)


def test_the_output_is_float32_under_bf16_autocast():
    m = nm.build_rul_model("fstar", 40.0, 20.0, backend="ref")
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = m(nm.ncmapss_inputs(batch()))
    assert out["rul"].dtype == torch.float32 and out["R"].dtype == torch.float32 and torch.isfinite(out["rul"]).all()


@pytest.mark.parametrize("kind", ["fstar", "a0"])
def test_padding_does_not_change_the_prediction(kind):
    """A segment alone and the same segment padded in a batch give the same RUL (causal blocks, masked mean)."""
    torch.manual_seed(0)
    m = nm.build_rul_model(kind, 40.0, 20.0, backend="ref").eval()
    b = batch(b=3, t=12)
    out = m(nm.ncmapss_inputs(b))["rul"]
    for i in range(3):
        n = int(b["length"][i])
        one = {"x": b["x"][i : i + 1, :n], "length_mask": b["length_mask"][i : i + 1, :n], "length": b["length"][i : i + 1]}
        assert torch.allclose(m(nm.ncmapss_inputs(one))["rul"], out[i : i + 1], atol=1e-4)


def test_phase_delta_must_be_off():
    """PLAN D19."""
    bb = FleetState(nm.group_sizes(), phase_delta=True, backend="ref")
    with pytest.raises(ValueError, match="phase-delta"):
        nm.RulNet(bb, "fstar")


def test_a_fstar_file_with_phase_delta_is_refused(tmp_path):
    f = tmp_path / "f.yaml"
    f.write_text("model: A1px_d64_m1\nlr: 0.001\nbatch_size: 16\nphase_delta: true\ntwo_stack: true\n")
    with pytest.raises(ValueError, match="phase-delta"):
        nm.build_rul_model("fstar", fstar_path=f, backend="ref")


def test_learning_rates_come_from_the_config_files():
    assert nm.learning_rate("fstar") == nm.load_fstar()["lr"]
    from models.registry import load_constants

    assert nm.learning_rate("a0") == load_constants()["architecture"]["A0"]["lr"]
    with pytest.raises(ValueError):
        nm.build_rul_model("nope")
