"""P10.1. The runner of the two final fits (train/train_p10.py; DEC-74). A tiny model and made-up flights; the real fit, the real dataset class and the real loss run.
What these tests cannot say: that the real model trains on the real data on the GPU. The smoke run (python -m train.train_p10 --smoke) is the first test of that."""
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data import datasets  # noqa: E402
from train import train_ngafid as tn  # noqa: E402
from train import train_p10 as tp  # noqa: E402

CHANNELS = ["AltMSL", "IAS", "VSpd", "c3", "c4", "c5"]
GROUPS = {"operational": [0, 1, 2], "monitoring": [3, 4], "mixed": [5]}
GROUP_ORDER = ("operational", "monitoring", "mixed")


class FakeStore:
    channels = CHANNELS
    n_channels = len(CHANNELS)
    groups = GROUPS

    def __init__(self, n_dev=20, n_hold=6):
        self.dev = list(range(1, n_dev + 1))
        self.holdout = set(range(100, 100 + n_hold))
        self.headers = {i: object() for i in list(self.dev) + sorted(self.holdout)}
        self.loaded = []

    def load(self, mi):
        self.loaded.append(int(mi))
        rng = np.random.default_rng(int(mi))
        t = 6 + int(mi) % 5
        x = rng.normal(size=(t, self.n_channels)).astype(np.float32)
        before = int(mi) % 2
        meta = SimpleNamespace(before_after=before, target_class=(1 + int(mi) % 19) if before else 0, master_index=int(mi), fold=1 + int(mi) % 4)
        return SimpleNamespace(x=x, nan_mask=~np.isfinite(x), meta=meta)


class Tiny(nn.Module):
    def __init__(self, sizes, seed=None):
        super().__init__()
        if seed is not None:
            torch.manual_seed(seed)
        c = sum(sizes.values())
        self.config = {"model": "Tiny", "sizes": dict(sizes)}
        self.enc = nn.Linear(2 * c, 8)
        self.b = nn.Linear(8, 1)
        self.i = nn.Linear(8, 19)

    def forward(self, inp):
        x = torch.cat([inp[f"x_{g}"] for g in GROUP_ORDER] + [inp[f"m_{g}"].to(inp["x_operational"].dtype) for g in GROUP_ORDER], dim=-1)
        m = inp["length_mask"].to(x.dtype).unsqueeze(-1)
        r = (torch.tanh(self.enc(x)) * m).sum(1) / m.sum(1).clamp(min=1.0)
        return {"binary_logit": self.b(r).squeeze(-1), "issue_logits": self.i(r), "R": r}


def build_tiny(name, sizes, backend="auto"):
    return Tiny(sizes)


@pytest.fixture(autouse=True)
def toy_pipeline(monkeypatch):
    """The data pipeline pieces that are not the subject of these tests are replaced by simple ones."""
    def prepare(x, mean, std):
        x = np.asarray(x, dtype=np.float64)
        miss = ~np.isfinite(x)
        return ((np.where(miss, 0.0, x) - mean) / np.maximum(std, 1e-6)).astype(np.float32), miss

    monkeypatch.setattr(datasets.ng, "prepare_input", prepare, raising=False)
    monkeypatch.setattr(datasets, "segment_phases", lambda a, i, v, cfg=None: np.zeros(len(a), dtype=np.int64))
    monkeypatch.setattr(datasets, "load_phase_config", lambda *a, **k: object())


def make_root(tmp_path, epochs=2, best=(2, 2, 2, 2)):
    root = tmp_path / "repo"
    (root / "configs").mkdir(parents=True)
    (root / "docs" / "results").mkdir(parents=True)
    shutil.copy(ROOT / "configs" / "plan_constants.yaml", root / "configs" / "plan_constants.yaml")
    (root / "configs" / "model_fstar.yaml").write_text(yaml.safe_dump({"model": "TinyF", "lr": 0.002, "batch_size": 4}))
    (root / "docs" / "results" / "P3_7_batch_size.json").write_text(json.dumps({"chosen": 5}))
    (root / "docs" / "results" / "P10_epochs.json").write_text(json.dumps({"schema": tp.EPOCHS_SCHEMA, "best_epochs": list(best), "epochs": epochs}))
    return root


def make_stats(tmp_path, store, ids=None):
    d = tmp_path / "stats"
    d.mkdir(exist_ok=True)
    n = store.n_channels
    (d / "ngafid_alldev.json").write_text(json.dumps({
        "schema": "ngafid_stats/1", "kind": "alldev", "fold": None, "channels": list(store.channels), "n_valid": [100] * n,
        "mean": [0.0] * n, "std": [1.0] * n, "n_flights": len(store.dev), "train_groups": [1, 2, 3, 4],
        "train_flight_ids": sorted(store.dev if ids is None else ids), "source": {},
    }))
    return d


def run(tmp_path, key="Fstar", epochs=2, smoke=False, store=None, stats=None, runs=None, root=None, **kw):
    store = store or FakeStore()
    return tp.train_one(key, root=root or make_root(tmp_path), runs_root=runs or tmp_path / "runs", store=store, epochs=epochs, smoke=smoke,
                        stats_dir=stats or make_stats(tmp_path, store), build=build_tiny, device="cpu", log=lambda *a: None, **kw), store


# ---------------------------------------------------------------------------------------------- what to train
def test_specs_come_from_the_files(tmp_path):
    s = tp.final_specs(make_root(tmp_path))
    assert s["Fstar"] == {"key": "Fstar", "model": "TinyF", "lr": 0.002, "batch_size": 4}
    assert s["A0"] == {"key": "A0", "model": "A0", "lr": None, "batch_size": 5}


def test_epochs_from_file(tmp_path):
    root = make_root(tmp_path, epochs=22, best=(22, 21, 28, 18))
    assert tp.epochs_from_file(root) == 22


@pytest.mark.parametrize("body", [
    None,
    {"schema": "other/1", "best_epochs": [2, 2, 2, 2], "epochs": 2},
    {"schema": tp.EPOCHS_SCHEMA, "best_epochs": [2, 2, 2], "epochs": 2},
    {"schema": tp.EPOCHS_SCHEMA, "best_epochs": [2, 2, 2, 2.5], "epochs": 2},
    {"schema": tp.EPOCHS_SCHEMA, "best_epochs": [22, 21, 28, 18], "epochs": 21},
    {"schema": tp.EPOCHS_SCHEMA, "best_epochs": [2, 2, 2, 2], "epochs": True},
    {"schema": tp.EPOCHS_SCHEMA, "best_epochs": [2, 2, 2, 2], "epochs": 0},
])
def test_bad_epochs_file_stops(tmp_path, body):
    root = make_root(tmp_path)
    f = root / "docs" / "results" / "P10_epochs.json"
    if body is None:
        f.unlink()
    else:
        f.write_text(json.dumps(body))
    with pytest.raises(tp.Stop):
        tp.epochs_from_file(root)


# ---------------------------------------------------------------------------------------------- a complete run
def test_complete_run(tmp_path):
    rec, store = run(tmp_path)
    d = tmp_path / "runs" / "P10_Fstar_alldev_s0"
    assert sorted(p.name for p in d.iterdir()) == ["commit.txt", "config.yaml", "env.txt", "final.json", "final.pt", "last.pt"]  # no best.pt, no metrics.json (no validation set)
    assert rec["epochs"] == rec["epochs_run"] == 2 and rec["n_flights"] == 20 and rec["seed"] == 0 and rec["val"] is None and rec["early_stop"] is False and rec["smoke"] is False
    assert rec["lr"] == 0.002 and rec["batch_size"] == 4 and rec["steps"] == 2 * 5  # 20 flights, batch 4
    assert rec["weights_sha256"] == tp.sha256_file(d / "final.pt") and rec["reload_check_rel_err"] <= tp.RELOAD_TOL
    assert rec == json.loads((d / "final.json").read_text())
    cfg = yaml.safe_load((d / "config.yaml").read_text())
    assert cfg["fit_config"]["max_epochs"] == 2 and cfg["fit_config"]["seed"] == 0 and cfg["kind"] == "alldev" and cfg["n_train"] == 20
    sd = torch.load(d / "final.pt", map_location="cpu", weights_only=True)
    assert set(sd) == set(Tiny({"a": 1}).state_dict()) and all(isinstance(v, torch.Tensor) for v in sd.values())


def test_no_holdout_flight_is_opened(tmp_path):
    _, store = run(tmp_path)
    assert store.loaded and not (set(store.loaded) & store.holdout)
    assert set(store.loaded) == set(store.dev)  # every DEV flight, once or more


def test_a0_uses_the_a0_values(tmp_path):
    rec, _ = run(tmp_path, key="A0")
    c = tn.load_constants()["architecture"]["A0"]["lr"]
    assert rec["run_id"] == "P10_A0_alldev_s0" and rec["lr"] == float(c) and rec["batch_size"] == 5


def test_rerun_is_skipped_and_changes_nothing(tmp_path):
    rec, store = run(tmp_path)
    f = tmp_path / "runs" / "P10_Fstar_alldev_s0" / "final.json"
    before = f.read_bytes()
    root = tmp_path / "repo"
    store2 = FakeStore()
    rec2 = tp.train_one("Fstar", root=root, runs_root=tmp_path / "runs", store=store2, epochs=2, stats_dir=tmp_path / "stats", build=build_tiny, device="cpu", log=lambda *a: None)
    assert rec2 == rec and f.read_bytes() == before and store2.loaded == []  # no flight was read


def test_another_epoch_count_after_completion_stops(tmp_path):
    run(tmp_path)
    with pytest.raises(tp.Stop):
        run(tmp_path, epochs=3, root=tmp_path / "repo", stats=tmp_path / "stats")


def test_stopped_run_resumes_and_gives_the_same_weights(tmp_path, monkeypatch):
    (tmp_path / "clean").mkdir()
    run(tmp_path / "clean")
    t = tmp_path / "crash"
    t.mkdir()
    real_fit = tn.fit

    def crashing(*a, **k):
        def hook(epoch, row):
            if epoch == 1:
                raise RuntimeError("simulated crash")
        return real_fit(*a, on_epoch_end=hook, **k)

    monkeypatch.setattr(tn, "fit", crashing)
    root, store = make_root(t), FakeStore()
    stats = make_stats(t, store)
    with pytest.raises(RuntimeError):
        tp.train_one("Fstar", root=root, runs_root=t / "runs", store=store, epochs=2, stats_dir=stats, build=build_tiny, device="cpu", log=lambda *a: None)
    d = t / "runs" / "P10_Fstar_alldev_s0"
    assert (d / "last.pt").exists() and not (d / "final.json").exists() and not (d / "final.pt").exists()
    assert tp.run_states(t / "runs", 2)[0][1] == "partial" and "1 of 2" in tp.run_states(t / "runs", 2)[0][2]
    monkeypatch.setattr(tn, "fit", real_fit)
    msgs = []
    rec = tp.train_one("Fstar", root=root, runs_root=t / "runs", store=FakeStore(), epochs=2, stats_dir=stats, build=build_tiny, device="cpu", log=msgs.append)
    assert any("resumed after epoch 1" in str(m) for m in msgs)
    a = torch.load(d / "final.pt", map_location="cpu", weights_only=True)
    b = torch.load(tmp_path / "clean" / "runs" / "P10_Fstar_alldev_s0" / "final.pt", map_location="cpu", weights_only=True)
    assert rec["epochs_run"] == 2 and all(torch.allclose(a[k], b[k], atol=1e-5) for k in a)


# ---------------------------------------------------------------------------------------------- guards: nothing is trained
def test_a_holdout_flight_in_dev_stops_before_training(tmp_path):
    store = FakeStore()
    store.dev.append(100)  # a HOLDOUT id listed as DEV (and in the statistics file)
    with pytest.raises(PermissionError):
        run(tmp_path, store=store)
    assert not (tmp_path / "runs").exists() and store.loaded == []


def test_second_holdout_guard(tmp_path, monkeypatch):
    """The runner asserts again that no HOLDOUT flight is in the data, also if the dataset class would let one through."""
    store = FakeStore()
    stats = make_stats(tmp_path, store)
    monkeypatch.setattr(datasets, "alldev_dataset", lambda st, ids, stats_dir=None, **k: SimpleNamespace(ids=list(ids) + [100], __len__=lambda: 0))
    with pytest.raises(PermissionError):
        run(tmp_path, store=store, stats=stats)
    assert not (tmp_path / "runs").exists()


def test_failed_reload_check_writes_no_final_json(tmp_path, monkeypatch):
    monkeypatch.setattr(tp, "reload_check", lambda *a, **k: 1.0)
    with pytest.raises(tp.Stop):
        run(tmp_path)
    d = tmp_path / "runs" / "P10_Fstar_alldev_s0"
    assert (d / "final.pt").exists() and not (d / "final.json").exists()


def test_statistics_file_that_does_not_list_dev_stops_before_training(tmp_path):
    store = FakeStore()
    stats = make_stats(tmp_path, store, ids=store.dev[:-1])
    with pytest.raises(ValueError):
        run(tmp_path, store=store, stats=stats)
    assert not (tmp_path / "runs").exists()


def test_folder_without_config_is_not_touched(tmp_path):
    d = tmp_path / "runs" / "P10_Fstar_alldev_s0"
    d.mkdir(parents=True)
    (d / "something.txt").write_text("x")
    with pytest.raises(tp.Stop):
        run(tmp_path)
    assert [p.name for p in d.iterdir()] == ["something.txt"]


def test_fit_that_ends_early_is_not_accepted(tmp_path, monkeypatch):
    real_fit = tn.fit

    def short(*a, **k):
        res = real_fit(*a, **k)
        res["stop_reason"] = "early_stop"
        return res

    monkeypatch.setattr(tn, "fit", short)
    with pytest.raises(tp.Stop):
        run(tmp_path)
    assert not (tmp_path / "runs" / "P10_Fstar_alldev_s0" / "final.json").exists()


def test_reload_check_catches_a_different_model(tmp_path):
    store = FakeStore()
    stats = make_stats(tmp_path, store)
    ds = datasets.alldev_dataset(store, sorted(store.dev), stats_dir=stats)
    groups = datasets.channel_groups(store)
    sizes = {g: len(i) for g, i in groups.items()}
    m = Tiny(sizes, seed=1)
    pt = tmp_path / "w.pt"
    torch.save(m.state_dict(), pt)
    assert tp.reload_check("x", m, lambda n, s, b: Tiny(s, seed=2), sizes, "auto", pt, ds, groups, torch.device("cpu")) <= tp.RELOAD_TOL
    other = Tiny(sizes, seed=3)
    torch.save(other.state_dict(), pt)  # final.pt holds other weights than the model in memory
    assert tp.reload_check("x", m, lambda n, s, b: Tiny(s, seed=2), sizes, "auto", pt, ds, groups, torch.device("cpu")) > 1e-3


def test_rel_err():
    a, b = torch.tensor([1.0, 2.0]), torch.tensor([1.0, 4.0])
    assert tp.rel_err(a, b) == pytest.approx(2.0 / (4.0 + 1e-8))
    assert tp.rel_err(b, b) == 0.0


# ---------------------------------------------------------------------------------------------- smoke
def test_smoke_run(tmp_path, monkeypatch):
    monkeypatch.setattr(tp, "SMOKE_FLIGHTS", 6)
    rec, store = run(tmp_path, epochs=1, smoke=True)
    assert rec["smoke"] is True and rec["n_flights"] == 6 and rec["epochs"] == rec["epochs_run"] == 1
    assert set(store.loaded) == set(sorted(store.dev)[:6])


def test_a_smoke_record_is_not_accepted_as_the_real_run(tmp_path):
    run(tmp_path, epochs=2, smoke=True)
    with pytest.raises(tp.Stop):
        run(tmp_path, epochs=2, smoke=False, root=tmp_path / "repo", stats=tmp_path / "stats")


# ---------------------------------------------------------------------------------------------- command line
def test_status_and_no_gpu_guard(tmp_path, monkeypatch, capsys):
    root = make_root(tmp_path, epochs=22, best=(22, 21, 28, 18))
    monkeypatch.setattr(tp, "REPO_ROOT", root)
    assert tp.main(["--status"]) == 0
    out = capsys.readouterr().out
    assert "P10_Fstar_alldev_s0" in out and "P10_A0_alldev_s0" in out and out.count("todo") == 2
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr("data.ngafid.NgafidStore", lambda *a, **k: pytest.fail("the store must not be opened without a GPU"), raising=False)
    assert tp.main(["--model", "all"]) == 1
    assert "no GPU" in capsys.readouterr().out
    assert not (root / "runs").exists()


def test_main_stops_without_the_epoch_file(tmp_path, monkeypatch, capsys):
    root = make_root(tmp_path)
    (root / "docs" / "results" / "P10_epochs.json").unlink()
    monkeypatch.setattr(tp, "REPO_ROOT", root)
    assert tp.main(["--model", "Fstar", "--device", "cpu"]) == 1
    assert "P10_epochs.json" in capsys.readouterr().out
