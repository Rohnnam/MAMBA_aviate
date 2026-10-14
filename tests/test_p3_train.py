"""P3.3 and G3.3. The training loop on synthetic data (CPU). Real-data runs are checked on the laptop."""
import json
import math
import time

import numpy as np
import pytest
import torch

from models import registry
from tests.p3_synth import GROUP_SIZES, Dummy, SynthDS, make_groups
from train import train_ngafid as tt


def cfg(**kw):
    base = dict(lr=1e-2, batch_size=16, seed=0, max_epochs=4, patience=5, precision="fp32")
    base.update(kw)
    return tt.FitConfig(**base)


@pytest.fixture
def dummy_registered():
    name = "DUMMY_G33"
    registry.register(name)(lambda group_sizes, backend: Dummy(group_sizes))
    yield name
    registry._BUILDERS.pop(name, None)


# ---------------------------------------------------------------------------------------------- G3.3
def test_g33_dummy_registry_model_trains_50_steps_on_all_p35_inputs(tmp_path, dummy_registered):
    torch.manual_seed(0)
    model = registry.build_model(dummy_registered, dict(GROUP_SIZES))  # through the registry
    ds = SynthDS(n=64)
    res = tt.fit(model, ds, None, make_groups(), cfg(max_steps=50, max_epochs=30), tmp_path / "g33", device="cpu")
    losses = res["step_losses"]
    assert res["steps"] == 50 and len(losses) == 50 and res["stop_reason"] == "max_steps"
    assert all(math.isfinite(v) for v in losses)
    assert np.mean(losses[-10:]) < 0.8 * np.mean(losses[:10])  # it learns


def test_g33_every_p35_input_reaches_the_output(dummy_registered):
    """Change one input at a time. The output must change. This is what 'uses all P3.5 inputs' means for the dummy."""
    torch.manual_seed(0)
    model = registry.build_model(dummy_registered, dict(GROUP_SIZES)).eval()
    from data.datasets import collate_ngafid
    from train.inputs import input_keys, make_inputs

    ds = SynthDS(n=8)
    inp = make_inputs(collate_ngafid([ds[i] for i in range(8)]), make_groups())
    base = model(inp)["binary_logit"].detach()
    assert sorted(inp) == sorted(input_keys())
    for k in input_keys():
        alt = dict(inp)
        v = inp[k]
        if k.startswith("x_"):
            alt[k] = v + 1.0
        elif k.startswith("m_"):
            alt[k] = ~v
        elif k == "phase":
            alt[k] = (v + 1) % 6
        elif k == "length_mask":
            alt[k] = v.clone()
            alt[k][:, 0] = False
        else:  # length
            alt[k] = v + 5
        assert not torch.allclose(model(alt)["binary_logit"].detach(), base), f"input {k} has no effect"


# ---------------------------------------------------------------------------------------------- schedule
def test_lr_schedule_values():
    f = tt.lr_factor
    total, wf = 200, 0.05  # warmup 10 steps
    assert f(0, total, wf) == pytest.approx(0.1) and f(9, total, wf) == pytest.approx(1.0)
    assert f(10, total, wf) == pytest.approx(1.0)
    assert f(10 + 95, total, wf) == pytest.approx(0.5, abs=1e-6)  # half-way through the cosine part
    assert f(total - 1, total, wf) < 1e-3
    assert all(0 <= f(s, total, wf) <= 1 for s in range(total))


def test_lr_follows_the_schedule_in_the_optimizer(tmp_path):
    torch.manual_seed(0)
    ds = SynthDS(n=32)
    c = cfg(max_epochs=2, batch_size=16)  # 4 steps in total
    res = tt.fit(Dummy(GROUP_SIZES), ds, SynthDS(n=16, seed=1), make_groups(), c, tmp_path / "lr", device="cpu")
    assert res["history"][-1]["lr_end"] == pytest.approx(c.lr * tt.lr_factor(4, 4, c.warmup_fraction), abs=1e-12)


def test_constants_are_read_from_the_plan_file():
    c = tt.config_from_constants(batch_size=8)
    assert (c.weight_decay, c.warmup_fraction, c.grad_clip, c.max_epochs, c.patience) == (0.01, 0.05, 1.0, 30, 5)
    assert (c.w_binary, c.w_issue, c.precision) == (1.0, 1.0, "bf16") and c.lr == pytest.approx(1e-3)


# ---------------------------------------------------------------------------------------------- loop behavior
def test_clip_is_called_with_the_plan_value(tmp_path, monkeypatch):
    seen = []
    real = torch.nn.utils.clip_grad_norm_

    def spy(params, max_norm, *a, **k):
        seen.append(max_norm)
        return real(params, max_norm, *a, **k)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", spy)
    tt.fit(Dummy(GROUP_SIZES), SynthDS(n=16), None, make_groups(), cfg(max_steps=3, grad_clip=1.0), tmp_path / "clip", device="cpu")
    assert seen == [1.0, 1.0, 1.0]


def test_bf16_autocast_runs_on_cpu(tmp_path):
    torch.manual_seed(0)
    res = tt.fit(Dummy(GROUP_SIZES), SynthDS(n=32), SynthDS(n=16, seed=1), make_groups(), cfg(precision="bf16", max_epochs=2), tmp_path / "bf", device="cpu")
    assert all(math.isfinite(r["train_loss"]) for r in res["history"])


def test_early_stop_after_patience(tmp_path):
    """lr 0: the model never changes, so the VAL AUROC never improves after epoch 1. Patience 2 -> 3 epochs."""
    torch.manual_seed(0)
    res = tt.fit(Dummy(GROUP_SIZES), SynthDS(n=32), SynthDS(n=32, seed=1), make_groups(), cfg(lr=0.0, patience=2, max_epochs=10), tmp_path / "es", device="cpu")
    assert res["epochs_run"] == 3 and res["stop_reason"] == "early_stop" and res["best_epoch"] == 1


def test_run_files_and_metrics(tmp_path):
    torch.manual_seed(0)
    d = tmp_path / "files"
    res = tt.fit(Dummy(GROUP_SIZES), SynthDS(n=64), SynthDS(n=32, seed=1), make_groups(), cfg(max_epochs=6), d, device="cpu")
    for f in ("metrics.json", "last.pt", "best.pt", "val_predictions.npz"):
        assert (d / f).exists(), f
    m = json.loads((d / "metrics.json").read_text())
    assert m["epochs_run"] == res["epochs_run"] and m["val"]["auroc"] > 0.9  # the synthetic signal is easy
    assert m["val"]["macro_f1"] is not None and "step_losses" not in m
    p = np.load(d / "val_predictions.npz")
    assert p["prob"].shape == (32,) and set(p.files) >= {"prob", "y_binary", "y_class", "master_index"}
    assert (res["train_gpu_hours"] > 0) and res["n_params"] > 0


def test_a_complete_run_is_skipped(tmp_path):
    torch.manual_seed(0)
    d = tmp_path / "skip"
    tt.fit(Dummy(GROUP_SIZES), SynthDS(n=32), SynthDS(n=16, seed=1), make_groups(), cfg(max_epochs=2), d, device="cpu")
    stamp = (d / "metrics.json").stat().st_mtime_ns
    time.sleep(0.01)
    m = tt.fit(Dummy(GROUP_SIZES), SynthDS(n=32), SynthDS(n=16, seed=1), make_groups(), cfg(max_epochs=2), d, device="cpu")
    assert (d / "metrics.json").stat().st_mtime_ns == stamp and m["epochs_run"] == 2


def test_metrics_json_is_written_one_time(tmp_path):
    (tmp_path / "x").mkdir()
    tt.write_metrics_once(tmp_path / "x", {"a": 1})
    with pytest.raises(FileExistsError):
        tt.write_metrics_once(tmp_path / "x", {"a": 2})


class Crash(Exception):
    pass


def test_resume_gives_the_same_result_as_an_uninterrupted_run(tmp_path):
    def run(d, crash_after=None):
        torch.manual_seed(0)
        model = Dummy(GROUP_SIZES)
        hook = None
        if crash_after:
            def hook(e, row):
                if e == crash_after:
                    raise Crash()
        return model, tt.fit(model, SynthDS(n=48), SynthDS(n=32, seed=1), make_groups(), cfg(max_epochs=5, seed=3), d, device="cpu", on_epoch_end=hook)

    m_full, r_full = run(tmp_path / "full")
    with pytest.raises(Crash):
        run(tmp_path / "cut", crash_after=2)
    assert not (tmp_path / "cut" / "metrics.json").exists() and (tmp_path / "cut" / "last.pt").exists()
    m_res, r_res = run(tmp_path / "cut")  # same command again
    assert r_res["epochs_run"] == r_full["epochs_run"] == 5
    assert r_res["val"]["auroc"] == pytest.approx(r_full["val"]["auroc"], abs=1e-9)
    for a, b in zip(m_full.state_dict().values(), m_res.state_dict().values()):
        assert torch.allclose(a, b, atol=1e-7)
    assert [round(h["train_loss"], 9) for h in r_res["history"]] == [round(h["train_loss"], 9) for h in r_full["history"]]


def test_nan_loss_stops(tmp_path):
    class Bad(Dummy):
        def forward(self, inputs):
            o = super().forward(inputs)
            o["binary_logit"] = o["binary_logit"] * float("nan")
            return o

    with pytest.raises(FloatingPointError):
        tt.fit(Bad(GROUP_SIZES), SynthDS(n=16), None, make_groups(), cfg(max_steps=2), tmp_path / "nan", device="cpu")


def test_the_epoch_order_depends_only_on_seed_and_epoch():
    from data.datasets import make_loader

    ds = SynthDS(n=32)
    a = [b["master_index"].tolist() for b in make_loader(ds, 8, shuffle=True, seed=3 * 100003 + 1)]
    torch.manual_seed(999)
    b = [b["master_index"].tolist() for b in make_loader(ds, 8, shuffle=True, seed=3 * 100003 + 1)]
    c = [b["master_index"].tolist() for b in make_loader(ds, 8, shuffle=True, seed=3 * 100003 + 2)]
    assert a == b and a != c


def test_parser_has_the_guards():
    a = tt.build_parser().parse_args(["--model", "A0", "--kind", "dev", "--fold", "0", "--batch-size", "8"])
    assert a.limit_train is None and a.limit_val is None and a.seed == 0 and a.runs_root == "runs"
    with pytest.raises(SystemExit):
        tt.build_parser().parse_args(["--model", "A0", "--kind", "dev", "--fold", "0"])  # no batch size: no silent default


def test_fit_shuffles_with_seed_and_epoch(tmp_path, monkeypatch):
    import data.datasets as dd

    seeds = []
    real = dd.make_loader

    def spy(ds, batch_size, shuffle=False, seed=0, **kw):
        if shuffle:
            seeds.append(seed)
        return real(ds, batch_size, shuffle=shuffle, seed=seed, **kw)

    monkeypatch.setattr(dd, "make_loader", spy)
    tt.fit(Dummy(GROUP_SIZES), SynthDS(n=16), SynthDS(n=16, seed=1), make_groups(), cfg(max_epochs=3, seed=7), tmp_path / "seeds", device="cpu")
    assert seeds == [7 * 100003, 7 * 100003 + 1, 7 * 100003 + 2]
