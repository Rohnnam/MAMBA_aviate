"""P8.9 (DEC-62). `python -m train.train_p8c` end to end on a toy model and made-up flights, with the real fit function of train/train_ngafid.py.

What is tested is the glue: that the fit function gets the planted TRAIN part and the planted VAL "with" part, that the run directory is what the statistics program reads, that a
second call is skipped, that the smoke run goes to its own folder and that a HOLDOUT flight stops the run. The real model and the real flights are exercised by the smoke runs
and the seven runs on the laptop.
"""
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("data.datasets")
pytest.importorskip("train.train_ngafid")
yaml = pytest.importorskip("yaml")

import p8c_rig as rig  # noqa: E402
import p8c_toy as toy  # noqa: E402

from audit import p8_suite as su  # noqa: E402
from train import train_p8c as tp  # noqa: E402


@pytest.fixture
def world(monkeypatch, tmp_path):
    h = toy.patch_world(monkeypatch)
    monkeypatch.setattr(tp, "SMOKE_ROOT", str(tmp_path / "smoke"))
    h["root"] = tmp_path / "runs"
    return h


def run(world, instance, extra=()):
    return tp.main(["--instance", instance, "--runs-root", str(world["root"]), "--device", "cpu", *extra])


def rdir(world, instance):
    return world["root"] / f"A1x_d64_m1_{instance.lower()}_lr1e-3_dev0_s0"


@pytest.mark.parametrize("instance", ["F5a", "F6", "F7c"])
def test_the_run_directory_is_what_the_statistics_program_reads(world, instance, capsys):
    assert run(world, instance) == 0
    d = rdir(world, instance)
    for n in ("config.yaml", "commit.txt", "env.txt", "metrics.json", "best.pt", "last.pt", "val_predictions.npz"):
        assert (d / n).is_file(), n
    cfg = yaml.safe_load((d / "config.yaml").read_text())
    ctx, sp = world["ctx"], su.spec_of(instance)
    cnt = su.counts(sp, ctx)
    assert cfg["instance"] == instance and cfg["task"] == "P8.9" and cfg["decision"] == "DEC-62" and cfg["fold"] == 0 and cfg["kind"] == "dev" and cfg["smoke"] is False
    assert cfg["n_train"] == cnt["train"]["n_kept"] and cfg["n_val"] == cnt["val"]["n_kept"] and cfg["limits"] == {"train": None, "val": None}
    assert cfg["planted"] == json.loads(json.dumps(su.describe(sp, ctx))) and cfg["expected_if_reliant"] == sp["expected"]
    fc = cfg["fit_config"]
    assert fc["lr"] == 0.001 and fc["batch_size"] == 16 and fc["seed"] == 0 and fc["precision"] == "bf16" and fc["max_epochs"] == 30 and fc["patience"] == 5
    assert cfg["model_config"]["group_sizes"] == {g: len(ix) for g, ix in rig.GROUPS.items()}
    mj = json.loads((d / "metrics.json").read_text())
    assert 0.0 <= mj["val"]["auroc"] <= 1.0 and mj["epochs_run"] >= 1 and mj["n_params"] == sum(p.numel() for p in world["model"].parameters())
    npz = np.load(d / "val_predictions.npz")
    kept_val = su.kept_ids(sp, ctx["val"].ids, ctx)
    assert npz["master_index"].tolist() == kept_val  # the VAL "with" set, in order
    assert "input checks passed" in capsys.readouterr().out


@pytest.mark.parametrize("instance", ["F5b", "F6", "F7a"])
def test_the_fit_function_gets_the_planted_train_part_and_the_planted_val_with_set(world, monkeypatch, instance):
    import train.train_ngafid as tn

    got = {}

    def spy(model, tr, va, groups, cfg, run_dir, device=None):
        got.update(tr=tr, va=va, cfg=cfg)
        return {"epochs_run": 1, "best_epoch": 0, "stop_reason": "spy", "val": {}, "train_gpu_hours": 0.0, "peak_gpu_mb": 0.0}

    monkeypatch.setattr(tn, "fit", spy)
    assert run(world, instance) == 0
    ctx, sp = world["ctx"], su.spec_of(instance)
    assert su.verify_plant(sp, ctx, ctx["train"], got["tr"]) >= 8 and su.verify_plant(sp, ctx, ctx["val"], got["va"]) >= 8
    assert got["tr"].ids == su.kept_ids(sp, ctx["train"].ids, ctx) and got["va"].ids == su.kept_ids(sp, ctx["val"].ids, ctx)
    assert got["cfg"].seed == 0 and got["cfg"].lr == 0.001


def test_a_complete_run_is_skipped_and_instances_do_not_collide(world, capsys):
    assert run(world, "F5a") == 0
    first = world["model"]
    assert run(world, "F5a") == 0
    assert world["model"] is first and "complete. Skipped." in capsys.readouterr().out
    assert run(world, "F5b") == 0
    assert rdir(world, "F5a").is_dir() and rdir(world, "F5b").is_dir()


def test_a_directory_without_config_is_not_touched(world, capsys):
    d = rdir(world, "F7b")
    d.mkdir(parents=True)
    (d / "keep.txt").write_text("x")
    assert run(world, "F7b") == 1
    assert (d / "keep.txt").read_text() == "x" and "STOP" in capsys.readouterr().out


@pytest.mark.parametrize("instance", ["F5a", "F6", "F7b"])
def test_the_smoke_run_has_its_own_folder_and_cuts_the_data(world, tmp_path, instance):
    world["ctx"] = rig.make_ctx(range(0, 130), range(200, 280))  # more flights than the smoke limits, so the cut is real
    assert run(world, instance, extra=("--smoke",)) == 0
    d = tmp_path / "smoke" / f"smoke_A1x_d64_m1_{instance.lower()}_lr1e-3_dev0_s0"
    cfg = yaml.safe_load((d / "config.yaml").read_text())
    ctx, sp = world["ctx"], su.spec_of(instance)
    n_tr, n_va = (min(64, len(su.kept_ids(sp, ctx[p_].ids, ctx))) for p_ in ("train", "val"))
    assert cfg["smoke"] is True and cfg["limits"] == {"train": 64, "val": 64} and cfg["n_train"] == n_tr and cfg["n_val"] == n_va and n_tr == 64
    assert su.kept_ids(sp, ctx["train"].ids, ctx)[:64] == su.datasets_for(sp, ctx, 64, 64)[0].ids  # the first 64 of the flights that stay
    assert json.loads((d / "metrics.json").read_text())["epochs_run"] == 1
    assert not rdir(world, instance).exists()


def test_a_holdout_flight_stops_the_run(world):
    world["ctx"]["train"].ids[3] = 9999
    with pytest.raises(PermissionError):
        run(world, "F5a")
    assert not rdir(world, "F5a").exists()


def test_a_wrong_plant_stops_the_run_before_the_first_step(world, monkeypatch):
    from audit.p8_plant import plant_oat

    monkeypatch.setattr(su, "transform_fn", lambda spec, ctx: (lambda it: plant_oat(it, 1.0, 99.0, 1.0, rig.OAT_COL)))
    with pytest.raises(AssertionError, match="expected"):
        run(world, "F5b")
    assert not rdir(world, "F5b").exists()


def test_worker_processes_give_the_same_run(world, tmp_path):
    assert run(world, "F5a") == 0
    a = json.loads((rdir(world, "F5a") / "metrics.json").read_text())
    world["root"] = tmp_path / "runs_workers"
    assert run(world, "F5a", extra=("--num-workers", "2")) == 0
    b = json.loads((rdir(world, "F5a") / "metrics.json").read_text())
    assert a["epochs_run"] == b["epochs_run"] and a["best_epoch"] == b["best_epoch"]
    assert a["val"]["auroc"] == pytest.approx(b["val"]["auroc"], abs=1e-9)
    assert b["fit_config"]["num_workers"] == 2
