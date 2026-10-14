"""The command line of train/train_ngafid.py, with a synthetic store (the plumbing: checks, guards, run directory, skip, resume)."""
import json

import pytest
import yaml

import data.datasets as dd
import data.ngafid as ng
from models import registry
from tests.p3_synth import GROUP_SIZES, Dummy, SynthDS, make_store
from train import train_ngafid as tt

NAME = "DUMMY_MAIN"


@pytest.fixture
def world(monkeypatch, tmp_path):
    store = make_store()
    registry.register(NAME)(lambda group_sizes, backend: Dummy(group_sizes))
    monkeypatch.setattr(ng, "NgafidStore", lambda *a, **k: store)
    monkeypatch.setattr(dd, "fold_datasets", lambda s, kind, k, **kw: (SynthDS(n=48), SynthDS(n=32, seed=1)))
    yield store, tmp_path
    registry._BUILDERS.pop(NAME, None)


def argv(root, *extra):
    return ["--model", NAME, "--kind", "dev", "--fold", "1", "--seed", "2", "--batch-size", "16", "--max-epochs", "2",
            "--runs-root", str(root), "--device", "cpu", "--backend", "ref", *extra]


def test_main_runs_and_writes_the_run_directory(world, capsys):
    _, root = world
    assert tt.main(argv(root)) == 0
    d = root / f"{NAME}_dev1_s2"
    for f in ("config.yaml", "commit.txt", "env.txt", "metrics.json", "last.pt", "best.pt", "val_predictions.npz"):
        assert (d / f).exists(), f
    cfg = yaml.safe_load((d / "config.yaml").read_text())
    assert cfg["g3_4"]["val_groups"] == [2] and cfg["fit_config"]["seed"] == 2 and cfg["fit_config"]["weight_decay"] == 0.01
    assert json.loads((d / "metrics.json").read_text())["epochs_run"] == 2
    assert tt.main(argv(root)) == 0 and "complete" in capsys.readouterr().out  # the second call skips


def test_main_stops_on_a_bad_fold(world):
    store, root = world
    store.headers[store.splits["dev_folds"]["1"][0]] = type(store.headers[1])(fold=1)  # a TRAIN flight gets the VAL group of dev fold 1
    with pytest.raises(AssertionError, match="G3.4"):
        tt.main(argv(root))
    assert not (root / f"{NAME}_dev1_s2").exists()  # nothing was started


def test_main_refuses_a_holdout_flight(world, monkeypatch):
    store, root = world
    bad = SynthDS(n=48)
    bad.ids = [min(store.holdout)] + bad.ids[1:]
    monkeypatch.setattr(dd, "fold_datasets", lambda s, kind, k, **kw: (bad, SynthDS(n=32, seed=1)))
    with pytest.raises(PermissionError, match="HOLDOUT"):
        tt.main(argv(root))


def test_main_does_not_touch_a_directory_without_config(world, capsys):
    _, root = world
    (root / f"{NAME}_dev1_s2").mkdir()
    assert tt.main(argv(root)) == 1 and "STOP" in capsys.readouterr().out


def test_main_limits_cut_the_lists(world, monkeypatch):
    _, root = world
    seen = {}
    real = tt.fit

    def spy(model, tr, va, *a, **k):
        seen["n"] = (len(tr), len(va))
        return real(model, tr, va, *a, **k)

    monkeypatch.setattr(tt, "fit", spy)
    assert tt.main(argv(root, "--limit-train", "20", "--limit-val", "10")) == 0
    assert seen["n"] == (20, 10)


def test_main_resumes_after_a_crash(world, monkeypatch):
    _, root = world
    real = tt.fit

    def crashing(*a, **k):
        def hook(e, row):
            if e == 1:
                raise RuntimeError("power cut")
        return real(*a, on_epoch_end=hook, **{x: v for x, v in k.items() if x != "on_epoch_end"})

    monkeypatch.setattr(tt, "fit", crashing)
    with pytest.raises(RuntimeError):
        tt.main(argv(root))
    monkeypatch.setattr(tt, "fit", real)
    assert tt.main(argv(root)) == 0  # same command again: resumes
    assert json.loads((root / f"{NAME}_dev1_s2" / "metrics.json").read_text())["epochs_run"] == 2
