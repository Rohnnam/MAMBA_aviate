"""P5.9. The N-CMAPSS trainer (train/train_ncmapss.py) on synthetic data (CPU)."""
import json
import math

import numpy as np
import pytest
import torch

from data import datasets as dd
from models import ncmapss_models as nm
from tests.p5n_synth import make_world
from train import train_ncmapss as tn


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return make_world(tmp_path_factory.mktemp("world"))


def cfg(**kw):
    base = dict(lr=1e-3, batch_size=8, seed=0, max_epochs=4, patience=5, precision="fp32")
    base.update(kw)
    return tn.FitConfig(**base)


def datasets(world):
    store, sp = world
    stats = dd.ncmapss_stats(store, sp)
    return store, stats, dd.NcmapssDataset(store, "train", stats["mean"], stats["std"]), dd.NcmapssDataset(store, "val", stats["mean"], stats["std"])


def model_for(store, tr, seed=0):
    torch.manual_seed(seed)
    ym, ys = tn.y_statistics(store, tr.index)
    return nm.build_rul_model("fstar", ym, ys, backend="ref")


# ---------------------------------------------------------------------------------------------- metrics
def test_nasa_score_values():
    e = math.e
    assert tn.nasa_terms([0.0], [0.0])[0] == pytest.approx(0.0)
    assert tn.nasa_terms([-13.0], [0.0])[0] == pytest.approx(e - 1)  # 13 cycles early: exp(13/13) - 1
    assert tn.nasa_terms([10.0], [0.0])[0] == pytest.approx(e - 1)  # 10 cycles late: exp(10/10) - 1
    assert tn.nasa_terms([20.0], [0.0])[0] > tn.nasa_terms([-20.0], [0.0])[0]  # late costs more than early
    assert np.isfinite(tn.nasa_terms([1e6], [0.0])).all()


def test_rul_metrics():
    m = tn.rul_metrics([1.0, 2.0, 5.0], [1.0, 4.0, 2.0])
    assert m["rmse"] == pytest.approx(math.sqrt((0 + 4 + 9) / 3)) and m["mae"] == pytest.approx(5 / 3) and m["bias"] == pytest.approx(1 / 3) and m["n"] == 3
    assert m["nasa_score"] == pytest.approx(math.expm1(2 / 13) + math.expm1(3 / 10))
    assert tn.rul_metrics([], [])["n"] == 0
    with pytest.raises(ValueError):
        tn.rul_metrics([1.0], [1.0, 2.0])


# ---------------------------------------------------------------------------------------------- the fit
def test_y_statistics_use_the_train_segments_only(world):
    store, stats, tr, va = datasets(world)
    ym, ys = tn.y_statistics(store, tr.index)
    y = store.arrays["y"].astype(float)
    assert ym == pytest.approx(y[tr.index].mean()) and ys == pytest.approx(y[tr.index].std())
    assert ym != pytest.approx(y.mean())  # the VAL and EVAL units are not in it


def test_the_run_learns_and_writes_the_files(world, tmp_path):
    store, stats, tr, va = datasets(world)
    model = model_for(store, tr)
    res = tn.fit_rul(model, tr, va, cfg(max_epochs=6), tmp_path / "r", device="cpu", log=lambda *a: None)
    d = tmp_path / "r"
    assert {p.name for p in d.iterdir()} >= {"metrics.json", "last.pt", "best.pt", "val_predictions.npz"}
    assert res["history"][-1]["train_loss"] < res["history"][0]["train_loss"]
    assert res["val"]["rmse"] < res["history"][0]["val_rmse"] + 1e-9 and res["best_epoch"] >= 1 and res["stop_reason"] in ("max_epochs", "early_stop")
    mj = json.loads((d / "metrics.json").read_text())
    assert mj["fit_config"]["max_epochs"] == 6 and mj["n_params"] == model.n_params and mj["val"]["n"] == len(va)
    z = np.load(d / "val_predictions.npz")
    assert set(z.files) == {"pred", "y", "unit", "cycle", "fc", "hs"} and set(np.unique(z["unit"])) == {10, 16}


def test_best_checkpoint_is_the_lowest_val_rmse(world, tmp_path):
    store, stats, tr, va = datasets(world)
    model = model_for(store, tr)
    c = cfg(max_epochs=5)
    res = tn.fit_rul(model, tr, va, c, tmp_path / "r", device="cpu", log=lambda *a: None)
    rm = [h["val_rmse"] for h in res["history"]]
    assert res["best_epoch"] == int(np.argmin(rm)) + 1 and res["val"]["rmse"] == pytest.approx(min(rm))
    fresh = model_for(store, tr, seed=5)
    fresh.load_state_dict(torch.load(tmp_path / "r" / "best.pt", weights_only=True))
    ev = tn.evaluate_rul(fresh, dd.make_loader(va, c.batch_size), torch.device("cpu"), c)
    assert tn.rul_metrics(ev["pred"], ev["y"])["rmse"] == pytest.approx(res["val"]["rmse"], abs=1e-6)


def test_early_stop_is_on_the_val_rmse_and_lower_is_better(world, tmp_path, monkeypatch):
    store, stats, tr, va = datasets(world)
    model = model_for(store, tr)
    seq = iter([3.0, 2.0, 2.5, 2.6, 2.7, 2.8, 2.9, 3.0])  # the RMSE of epochs 1, 2, ... : best at epoch 2

    def fake(model, loader, device, c):
        r = next(seq)
        y = np.zeros(len(va))
        return {"pred": y + r, "y": y, "unit": np.zeros(len(va), int), "cycle": np.zeros(len(va), int), "fc": np.zeros(len(va), int), "hs": np.zeros(len(va), int), "loss": r * r}

    monkeypatch.setattr(tn, "evaluate_rul", fake)
    res = tn.fit_rul(model, tr, va, cfg(max_epochs=30, patience=3), tmp_path / "r", device="cpu", log=lambda *a: None)
    assert res["best_epoch"] == 2 and res["epochs_run"] == 5 and res["stop_reason"] == "early_stop"
    assert res["val"]["rmse"] == pytest.approx(2.0)


class Crash(Exception):
    pass


def test_resume_gives_the_same_result_as_an_uninterrupted_run(world, tmp_path):
    store, stats, tr, va = datasets(world)

    def run(d, crash_after=None):
        model = model_for(store, tr)
        hook = None
        if crash_after:
            def hook(e, row):
                if e == crash_after:
                    raise Crash()
        return model, tn.fit_rul(model, tr, va, cfg(max_epochs=5, seed=3), d, device="cpu", on_epoch_end=hook, log=lambda *a: None)

    m_full, r_full = run(tmp_path / "full")
    with pytest.raises(Crash):
        run(tmp_path / "cut", crash_after=2)
    assert not (tmp_path / "cut" / "metrics.json").exists() and (tmp_path / "cut" / "last.pt").exists()
    m_res, r_res = run(tmp_path / "cut")
    assert r_res["epochs_run"] == r_full["epochs_run"] and r_res["val"]["rmse"] == pytest.approx(r_full["val"]["rmse"], abs=1e-9)
    for a, b in zip(m_full.state_dict().values(), m_res.state_dict().values()):
        assert torch.allclose(a, b, atol=1e-7)
    assert [round(h["train_loss"], 9) for h in r_res["history"]] == [round(h["train_loss"], 9) for h in r_full["history"]]


def test_a_complete_run_is_skipped_and_metrics_are_written_once(world, tmp_path):
    store, stats, tr, va = datasets(world)
    model = model_for(store, tr)
    r1 = tn.fit_rul(model, tr, va, cfg(max_epochs=2), tmp_path / "r", device="cpu", log=lambda *a: None)
    seen = []
    r2 = tn.fit_rul(model_for(store, tr), tr, va, cfg(max_epochs=2), tmp_path / "r", device="cpu", log=seen.append)
    assert r2["val"] == r1["val"] and any("Skipped" in s for s in seen)
    with pytest.raises(FileExistsError):
        tn.write_metrics_once(tmp_path / "r", {"x": 1})


def test_the_loss_is_the_mse_on_the_raw_y(world, tmp_path, monkeypatch):
    """PLAN P5.9: MSE, target = raw Y. The first epoch's train loss equals the mean squared error of the predictions on the raw labels."""
    store, stats, tr, va = datasets(world)
    model = model_for(store, tr)
    torch.nn.init.zeros_(model.rul_head.weight)
    torch.nn.init.zeros_(model.rul_head.bias)  # prediction = y_mean for every segment
    c = cfg(max_epochs=1, batch_size=len(tr), lr=0.0)  # one batch, no learning
    res = tn.fit_rul(model, tr, va, c, tmp_path / "r", device="cpu", log=lambda *a: None)
    y = store.arrays["y"][tr.index].astype(float)
    assert res["history"][0]["train_loss"] == pytest.approx(np.mean((y - y.mean()) ** 2), rel=1e-5)


def test_a_nan_loss_stops(world, tmp_path):
    store, stats, tr, va = datasets(world)
    model = model_for(store, tr)
    model.rul_head.bias.data.fill_(float("nan"))
    with pytest.raises(FloatingPointError):
        tn.fit_rul(model, tr, va, cfg(), tmp_path / "r", device="cpu", log=lambda *a: None)


def test_the_epoch_order_depends_only_on_seed_and_epoch(world):
    store, stats, tr, va = datasets(world)
    a = [b["cycle"].tolist() + b["unit"].tolist() for b in dd.make_loader(tr, 8, shuffle=True, seed=3 * 100003 + 1)]
    b = [b["cycle"].tolist() + b["unit"].tolist() for b in dd.make_loader(tr, 8, shuffle=True, seed=3 * 100003 + 1)]
    c = [b["cycle"].tolist() + b["unit"].tolist() for b in dd.make_loader(tr, 8, shuffle=True, seed=3 * 100003 + 2)]
    assert a == b and a != c


# ---------------------------------------------------------------------------------------------- EVAL units (R15)
def test_fit_never_builds_the_eval_dataset_and_final_eval_does_it_once(world, tmp_path, monkeypatch):
    store, sp = world
    splits = []
    orig = dd.NcmapssDataset.__init__

    def spy(self, store_, split, mean, std, eval_ok=False):
        splits.append((split, eval_ok))
        orig(self, store_, split, mean, std, eval_ok)

    monkeypatch.setattr(dd.NcmapssDataset, "__init__", spy)
    monkeypatch.setattr(tn, "NcmapssDataset", dd.NcmapssDataset)
    args = ["--model", "a0", "--seed", "0", "--batch-size", "8", "--runs-root", str(tmp_path), "--backend", "ref", "--max-epochs", "2", "--no-eval"]
    assert tn.main(args, store=store, stats_path=sp) == 0
    assert {s for s, _ in splits} == {"train", "val"}  # nothing read EVAL during the fit
    assert not (tmp_path / "A0N_ds02_s0" / "eval_metrics.json").exists()
    splits.clear()
    assert tn.main(args[:-1], store=store, stats_path=sp) == 0  # same run, now with the final evaluation: the fit is skipped
    assert splits == [("train", False), ("val", False), ("eval", True)]
    ev = json.loads((tmp_path / "A0N_ds02_s0" / "eval_metrics.json").read_text())
    assert ev["n_eval_units"] == 3 and ev["eval"]["n"] == len(store.indices("eval")) and set(ev["by_unit"]) == {"11", "14", "15"}
    assert ev["dev_fc"] == [3] and ev["fc_seen_in_dev"]["n"] + ev["fc_not_seen_in_dev"]["n"] == ev["eval"]["n"]
    assert {ev["by_unit"][u]["fc"] for u in ev["by_unit"]} == {1, 2, 3}
    mp = ev["mean_predictor"]
    ytr = store.arrays["y"][store.indices("train")].astype(float).mean()
    assert mp["y_mean_train"] == pytest.approx(ytr, rel=1e-6)
    assert mp["rmse"] == pytest.approx(tn.rul_metrics(np.full(ev["eval"]["n"], ytr), np.load(tmp_path / "A0N_ds02_s0" / "eval_predictions.npz")["y"])["rmse"], rel=1e-5)
    z = np.load(tmp_path / "A0N_ds02_s0" / "eval_predictions.npz")
    assert set(np.unique(z["unit"])) == {11, 14, 15}
    before = (tmp_path / "A0N_ds02_s0" / "eval_metrics.json").read_text()
    assert tn.main(args[:-1], store=store, stats_path=sp) == 0
    assert (tmp_path / "A0N_ds02_s0" / "eval_metrics.json").read_text() == before  # written one time
    with pytest.raises(FileExistsError):
        tn._write_json_once(tmp_path / "A0N_ds02_s0" / "eval_metrics.json", {})


def test_final_eval_needs_a_finished_run(world, tmp_path):
    store, sp = world
    stats = dd.ncmapss_stats(store, sp)
    tr = dd.NcmapssDataset(store, "train", stats["mean"], stats["std"])
    with pytest.raises(RuntimeError, match="R15"):
        tn.final_eval(tmp_path / "nothing", model_for(store, tr), store, stats, cfg(), "cpu")


def test_the_dataset_itself_refuses_eval_without_the_flag(world):
    store, sp = world
    stats = dd.ncmapss_stats(store, sp)
    with pytest.raises(PermissionError):
        dd.NcmapssDataset(store, "eval", stats["mean"], stats["std"])


# ---------------------------------------------------------------------------------------------- the command
def test_main_writes_the_run_config_with_g54_and_the_scale(world, tmp_path):
    import yaml

    store, sp = world
    assert tn.main(["--model", "fstar", "--seed", "1", "--batch-size", "8", "--runs-root", str(tmp_path), "--backend", "ref", "--max-epochs", "1", "--no-eval"], store=store, stats_path=sp) == 0
    d = tmp_path / "FstarN_ds02_s1"
    c = yaml.safe_load((d / "config.yaml").read_text())
    assert c["g5_4"]["theta_or_xv_channels"] == [] and c["g5_4"]["n_w"] == 4 and c["model"] == "F*-N"
    assert c["y_mean"] == pytest.approx(store.arrays["y"][store.indices("train")].mean()) and c["units"]["eval"] == [11, 14, 15]
    assert c["fit_config"]["lr"] == nm.load_fstar()["lr"] and c["fit_config"]["batch_size"] == 8 and c["fit_config"]["seed"] == 1
    assert (d / "commit.txt").exists() and (d / "env.txt").exists()


def test_main_stops_on_a_directory_without_config(world, tmp_path, capsys):
    store, sp = world
    (tmp_path / "FstarN_ds02_s0").mkdir()
    assert tn.main(["--model", "fstar", "--batch-size", "8", "--runs-root", str(tmp_path)], store=store, stats_path=sp) == 1
    assert "STOP" in capsys.readouterr().out


def test_parser_choices():
    p = tn.build_parser()
    with pytest.raises(SystemExit):
        p.parse_args(["--model", "A0", "--batch-size", "8"])
    a = p.parse_args(["--model", "a0", "--batch-size", "8"])
    assert a.seed == 0 and a.num_workers == 0 and a.no_eval is False
