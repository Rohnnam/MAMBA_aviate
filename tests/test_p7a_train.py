"""P7.2, P7.3, P7.5. The GRL training loop and the launcher, on made-up numbers (the toy or real backbone with the reference backend, CPU)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pytest
import torch

import train.train_p7 as tp
from audit import erasure
from data import datasets
from data.datasets import NcmapssDataset, make_loader
from models import p7_models
from models.ncmapss_models import build_rul_model, learning_rate, ncmapss_inputs
from p7_synth import make_store2, make_wsum
from train.train_ncmapss import evaluate_rul, fit_rul, y_statistics
from train.train_ngafid import config_from_constants
from utils.seed import set_seed


@pytest.fixture()
def world(tmp_path, monkeypatch):
    store, stats = make_store2(tmp_path / "data")
    wsum, path, manifest = make_wsum(store, tmp_path)
    w = erasure.load_wsummaries(store, manifest=manifest)
    n_params = build_rul_model("fstar", 0.0, 1.0, backend="ref").n_params
    monkeypatch.setattr(tp, "EXPECTED_PARAMS", n_params)  # the real F*-N has 207,105; the number of the stand-in backbone is not
    return store, stats, w, tmp_path


def cfg_of(**over):
    base = dict(max_epochs=2, precision="fp32")
    base.update(over)
    return config_from_constants(8, 0, learning_rate("fstar"), **base)


def fresh(store, with_adversary=True):
    y_mean, y_std = y_statistics(store, store.indices("train"))
    set_seed(0)
    model = build_rul_model("fstar", y_mean, y_std, backend="ref")
    adv = erasure.Adversary(model.d_model, 6) if with_adversary else None  # built after the model, as in the launcher
    return model, adv


def datasets_of(store, stats):
    return NcmapssDataset(store, "train", stats["mean"], stats["std"]), NcmapssDataset(store, "val", stats["mean"], stats["std"])


def same_state(a, b):
    return all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))


def test_lambda_zero_gives_back_the_fstar_training_exactly(world):
    store, stats, w, tmp = world
    tr, va = datasets_of(store, stats)
    cfg = cfg_of()
    m1, _ = fresh(store, with_adversary=False)
    r1 = fit_rul(m1, tr, va, cfg, tmp / "a", device="cpu", log=lambda *_: None)
    m2, adv = fresh(store)
    wt = erasure.WTargets(store, w["wsum"], tr.index)
    r2 = tp.fit_rul_grl(m2, adv, 0.0, wt, tr, va, cfg, tmp / "b", device="cpu", log=lambda *_: None)
    assert same_state(m1, m2)
    assert [h["val_rmse"] for h in r1["history"]] == [h["val_rmse"] for h in r2["history"]]
    assert [h["train_loss"] for h in r1["history"]] == [h["train_loss"] for h in r2["history"]]
    assert r1["best_epoch"] == r2["best_epoch"]


def test_a_positive_lambda_changes_the_encoder(world):
    store, stats, w, tmp = world
    tr, va = datasets_of(store, stats)
    cfg = cfg_of(max_steps=4)
    wt = erasure.WTargets(store, w["wsum"], tr.index)
    out = {}
    for lam in (0.0, 3.0):
        m, adv = fresh(store)
        tp.fit_rul_grl(m, adv, lam, wt, tr, va, cfg, tmp / f"r{lam}", device="cpu", log=lambda *_: None)
        out[lam] = m
    assert not same_state(out[0.0], out[3.0])


def test_the_gradient_at_the_encoder_is_the_rul_gradient_plus_lambda_times_the_reversed_adversary_gradient(world):
    store, stats, w, tmp = world
    tr, va = datasets_of(store, stats)
    wt = erasure.WTargets(store, w["wsum"], tr.index)
    model, adv = fresh(store)
    batch = next(iter(make_loader(tr, 8, shuffle=False)))
    inp = ncmapss_inputs(batch)
    y = batch["y"]
    tgt = torch.from_numpy(wt.rows(batch["unit"].numpy(), batch["cycle"].numpy()))
    weight = float(model.y_std) ** 2
    params = [p for p in model.parameters() if p.requires_grad]

    def grads(include_rul, lam):
        model.zero_grad(set_to_none=True)
        out = model(inp)
        loss = 0.0
        if include_rul:
            loss = loss + torch.mean((out["rul"].float() - y) ** 2)
        if lam is not None:
            loss = loss + weight * erasure.adversary_loss(adv(out["R"], lam), tgt)
        loss.backward()
        return [torch.zeros_like(p) if p.grad is None else p.grad.clone() for p in params]

    g_rul = grads(True, None)
    g_adv1 = grads(False, 1.0)  # the reversed adversary gradient for lambda 1
    g_total3 = grads(True, 3.0)
    assert sum(float(g.abs().sum()) for g in g_adv1) > 0
    for a, b, c in zip(g_rul, g_adv1, g_total3):
        assert torch.allclose(c, a + 3.0 * b, rtol=1e-4, atol=1e-5 * max(1.0, float(a.abs().max())))


def test_evaluate_grl_gives_the_same_predictions_as_evaluate_rul(world):
    store, stats, w, tmp = world
    tr, va = datasets_of(store, stats)
    model, adv = fresh(store)
    wt = erasure.WTargets(store, w["wsum"], tr.index)
    cfg = cfg_of()
    loader = make_loader(va, 8, shuffle=False)
    a = evaluate_rul(model, loader, torch.device("cpu"), cfg)
    b = tp.evaluate_grl(model, adv, wt, loader, torch.device("cpu"), cfg)
    assert np.array_equal(a["pred"], b["pred"]) and np.array_equal(a["unit"], b["unit"]) and a["loss"] == b["loss"]
    assert np.isfinite(b["adv_loss"]) and b["adv_loss"] > 0


def test_resume_after_a_crash_reaches_the_same_weights_as_an_uninterrupted_run(world, monkeypatch):
    store, stats, w, tmp = world
    tr, va = datasets_of(store, stats)
    cfg = cfg_of(max_epochs=3)
    wt = erasure.WTargets(store, w["wsum"], tr.index)
    m1, a1 = fresh(store)
    tp.fit_rul_grl(m1, a1, 1.0, wt, tr, va, cfg, tmp / "straight", device="cpu", log=lambda *_: None)

    calls = {"n": 0}
    real = tp.evaluate_grl

    def crash(*args, **kw):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("simulated crash in epoch 2")
        return real(*args, **kw)

    monkeypatch.setattr(tp, "evaluate_grl", crash)
    m2, a2 = fresh(store)
    with pytest.raises(RuntimeError):
        tp.fit_rul_grl(m2, a2, 1.0, wt, tr, va, cfg, tmp / "crashed", device="cpu", log=lambda *_: None)
    assert (tmp / "crashed" / "last.pt").exists() and not (tmp / "crashed" / "metrics.json").exists()
    monkeypatch.setattr(tp, "evaluate_grl", real)
    m3, a3 = fresh(store)
    tp.fit_rul_grl(m3, a3, 1.0, wt, tr, va, cfg, tmp / "crashed", device="cpu", log=lambda *_: None)
    assert same_state(m1, m3) and same_state(a1, a3)
    assert (tmp / "crashed" / "metrics.json").exists()


def run_main(world, extra, runs="runs"):
    store, stats, w, tmp = world
    return tp.main([*extra, "--batch-size", "8", "--max-epochs", "2", "--runs-root", str(tmp / runs), "--device", "cpu", "--backend", "ref"], store=store, stats=stats, wsum=w)


FILES = ("config.yaml", "commit.txt", "env.txt", "last.pt", "best.pt", "val_predictions.npz", "metrics.json")


def test_grl_run_writes_the_run_files_and_a_best_pt_that_loads_as_fstar_n(world, monkeypatch):
    store, stats, w, tmp = world
    seen = []
    orig = datasets.NcmapssDataset.__init__

    def spy(self, store_, split, mean, std, eval_ok=False):
        seen.append((split, eval_ok))
        orig(self, store_, split, mean, std, eval_ok=eval_ok)

    monkeypatch.setattr(datasets.NcmapssDataset, "__init__", spy)
    assert run_main(world, ["--variant", "grl", "--lam", "0.3"]) == 0
    run = tmp / "runs" / "GRL_l0.3_ds02_s0"
    for f in FILES:
        assert (run / f).exists(), f
    assert not (run / "eval_metrics.json").exists() and not (run / "eval_predictions.npz").exists()
    assert {s for s, _ in seen} == {"train", "val"} and not any(ok for _, ok in seen)  # R15: no EVAL
    y_mean, y_std = y_statistics(store, store.indices("train"))
    model = build_rul_model("fstar", y_mean, y_std, backend="ref")
    model.load_state_dict(torch.load(run / "best.pt", map_location="cpu", weights_only=True))
    m = json.loads((run / "metrics.json").read_text())
    assert m["grl"]["lambda"] == 0.3 and m["grl"]["adversary_params"] == 64 * 64 + 64 + 64 * 6 + 6
    assert all("train_adv_loss" in h and "val_adv_loss" in h and np.isfinite(h["val_adv_loss"]) for h in m["history"])
    import yaml

    cfg = yaml.safe_load((run / "config.yaml").read_text())
    g = cfg["grl"]
    assert g["lambda"] == 0.3 and g["targets"] == list(erasure.W_SUMMARIES) and g["lambda_schedule"] == "constant" and g["fc_target"].startswith("none")
    assert g["adv_weight"] == pytest.approx(y_std**2) and g["target_fit_units"] == store.units("train") and len(g["target_mean_train"]) == 6
    assert cfg["decision"] == "DEC-55" and cfg["task"] == "P7.2" and cfg["n_params"] == model.n_params
    ck = torch.load(run / "last.pt", map_location="cpu", weights_only=False)
    assert set(ck) == {"model", "adversary", "opt", "sched", "state"}


def test_a_finished_run_is_skipped_on_the_second_call(world, capsys):
    assert run_main(world, ["--variant", "grl", "--lam", "0.01"]) == 0
    capsys.readouterr()
    assert run_main(world, ["--variant", "grl", "--lam", "0.01"]) == 0
    assert "complete" in capsys.readouterr().out


def test_f4_uses_the_f4_lambda_and_its_own_run_id(world):
    assert run_main(world, ["--variant", "f4"]) == 0
    run = world[3] / "runs" / "F4_ds02_s0"
    assert json.loads((run / "metrics.json").read_text())["grl"]["lambda"] == 10.0
    assert run_main(world, ["--variant", "f4", "--lam", "3", "--run-id", "F4_other"]) == 1


@pytest.mark.parametrize("extra", [["--variant", "grl"], ["--variant", "grl", "--lam", "2"], ["--variant", "regime", "--lam", "1"]])
def test_bad_lambda_arguments_stop(world, extra, capsys):
    assert run_main(world, extra) == 1
    assert "STOP" in capsys.readouterr().out


def test_regime_run_uses_fit_rul_and_writes_the_normalizer(world, monkeypatch):
    store, stats, w, tmp = world
    monkeypatch.setattr(tp, "fit_regime_normalizer", lambda st, sts, k, seed=0: p7_models.fit_regime_normalizer(st, sts, 3, seed=seed, min_steps=20))
    assert run_main(world, ["--variant", "regime"]) == 0
    run = tmp / "runs" / "REGN_ds02_s0"
    for f in (*FILES, "regime_normalizer.npz"):
        assert (run / f).exists(), f
    rn = erasure.RegimeNormalizer.load(run / "regime_normalizer.npz")
    import yaml

    cfg = yaml.safe_load((run / "config.yaml").read_text())
    assert cfg["regime"]["k"] == 3 and cfg["regime"]["counts"] == rn.counts.tolist() and cfg["grl"] == {}
    assert json.loads((run / "metrics.json").read_text()).get("grl") is None
    # a second call keeps the saved normalizer
    before = (run / "regime_normalizer.npz").read_bytes()
    assert run_main(world, ["--variant", "regime"]) == 0
    assert (run / "regime_normalizer.npz").read_bytes() == before


def test_a_run_directory_without_config_is_not_touched(world, capsys):
    store, stats, w, tmp = world
    (tmp / "runs" / "GRL_l1_ds02_s0").mkdir(parents=True)
    assert run_main(world, ["--variant", "grl", "--lam", "1"]) == 1
    assert "STOP" in capsys.readouterr().out and list((tmp / "runs" / "GRL_l1_ds02_s0").iterdir()) == []


def test_wrong_parameter_count_stops(world, monkeypatch, capsys):
    monkeypatch.setattr(tp, "EXPECTED_PARAMS", 207_105 + 1)
    assert run_main(world, ["--variant", "grl", "--lam", "1"]) == 1
    assert "DEC-55 expects" in capsys.readouterr().out
