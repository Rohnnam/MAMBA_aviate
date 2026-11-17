"""P8.2, P8.3 (DEC-61). `python -m train.train_p8` end to end on a toy model and made-up flights, with the real fit function of train/train_ngafid.py.

What is tested is the glue: that the model sees masked channels in every batch of training and of evaluation, that the run directory is what R8.2 reads, that a
second call is skipped, that the smoke run goes to its own folder and that a HOLDOUT flight stops the run. The real F* model and the real data are exercised by the
smoke run and the four runs on the laptop.
"""
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("data.datasets")
pytest.importorskip("train.train_ngafid")
yaml = pytest.importorskip("yaml")

from torch import nn  # noqa: E402

from train import train_p8 as tp  # noqa: E402

OP = [18, 19, 20, 21, 22]
MIX = [6, 9]
MON = [i for i in range(23) if i not in OP and i not in MIX]
GROUPS = {"operational": OP, "monitoring": MON, "mixed": MIX}


class Toy(nn.Module):
    """Causal stand-in with the interface of FleetState. It records, at every forward call, what it was given in the groups."""

    def __init__(self, d=8):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.ctx = nn.Linear(2 * len(OP), d)
        self.health = nn.Linear(2 * (len(MON) + len(MIX)) + d, d)
        self.head = nn.Linear(d, 1)
        self.issue = nn.Linear(d, 19)
        for p in self.parameters():
            p.data = torch.randn(p.shape, generator=g) * 0.3
        self.seen = []
        self.config = {"model": "toy"}

    def forward(self, inp):
        lm = inp["length_mask"]
        self.seen.append({g: (float(inp[f"x_{g}"][lm].abs().max()), bool(inp[f"m_{g}"][lm].all()), bool(inp[f"m_{g}"][lm].any())) for g in GROUPS} | {"phase": int(inp["phase"][lm].abs().max())})

        def cat(gs):
            x = torch.cat([inp[f"x_{g}"] for g in gs], -1)
            return torch.cat([x, torch.cat([inp[f"m_{g}"] for g in gs], -1).to(x.dtype)], -1)

        c = torch.tanh(self.ctx(cat(["operational"])))
        cs = torch.cumsum(c, 1) / torch.arange(1, c.shape[1] + 1, device=c.device).view(1, -1, 1)
        h = torch.tanh(self.health(torch.cat([cat(["monitoring", "mixed"]), cs], -1)))
        m = lm.to(torch.float32).unsqueeze(-1)
        r = (h.float() * m).sum(1) / m.sum(1).clamp(min=1.0)
        r = r.to(self.head.weight.dtype)
        return {"binary_logit": self.head(r).squeeze(-1), "issue_logits": self.issue(r), "R": r}


def make_item(mi, t=None):
    rng = np.random.default_rng(mi)
    t = t or int(rng.integers(25, 60))
    x = rng.normal(size=(t, 23)).astype(np.float32)
    y = int(mi % 2)
    x[:, OP[0]] += 1.5 * y  # an operational signal, so that a model can learn something
    miss = rng.random((t, 23)) < 0.05
    x[miss] = 0.0
    return {"x": x, "miss": miss, "phase": rng.integers(0, 6, size=t).astype(np.int64), "y_binary": y, "y_class": int(1 + mi % 19) if y else 0, "master_index": int(mi), "fold": 2}


class FakeDS:
    def __init__(self, ids):
        self.ids = list(ids)

    def __len__(self):
        return len(self.ids)

    def item(self, mi):
        return make_item(mi)

    def __getitem__(self, i):
        return self.item(self.ids[i])


class FakeStore:
    holdout = frozenset({9999})
    channels = [f"ch{i}" for i in range(23)]


@pytest.fixture
def rig(monkeypatch, tmp_path):
    from data import ngafid as ng
    from data import datasets as ds
    import models.registry as reg
    import train.checks as chk

    holder = {"model": None, "train_ids": list(range(0, 48)), "val_ids": list(range(100, 124))}
    store = FakeStore()
    monkeypatch.setattr(ng, "NgafidStore", lambda: store, raising=False)
    monkeypatch.setattr(chk, "check_fold", lambda s, kind, k: {"kind": kind, "fold": int(k), "n_train": 48, "n_val": 24})
    monkeypatch.setattr(ds, "channel_groups", lambda s: {g: torch.tensor(ix) for g, ix in GROUPS.items()})
    monkeypatch.setattr(ds, "fold_datasets", lambda s, kind, k: (FakeDS(holder["train_ids"]), FakeDS(holder["val_ids"])))

    def build(name, group_sizes, backend="auto"):
        assert group_sizes == {g: len(ix) for g, ix in GROUPS.items()}
        holder["model"] = Toy()
        return holder["model"]

    monkeypatch.setattr(reg, "build_model", build)
    monkeypatch.setattr(tp, "SMOKE_ROOT", str(tmp_path / "smoke"))
    holder["root"] = tmp_path / "runs"
    return holder


def run(rig, variant, fold=0, extra=()):
    return tp.main(["--variant", variant, "--fold", str(fold), "--runs-root", str(rig["root"]), "--device", "cpu", *extra])


@pytest.mark.parametrize("variant,masked_groups,kept_groups", [("oponly", ["monitoring", "mixed"], ["operational"]), ("mononly", ["operational"], ["monitoring", "mixed"])])
def test_the_model_only_ever_sees_the_masked_input(rig, variant, masked_groups, kept_groups, capsys):
    assert run(rig, variant) == 0
    seen = rig["model"].seen
    assert len(seen) >= 6  # training batches and evaluation batches
    for s in seen:
        for g in masked_groups:
            assert s[g][0] == 0.0 and s[g][1] is True  # all values 0 and every valid step marked missing
        assert any(s[g][0] > 0 for g in kept_groups)
        assert s["phase"] == (0 if variant == "mononly" else s["phase"])
    assert any(s["phase"] > 0 for s in seen) == (variant == "oponly")
    assert "input checks passed" in capsys.readouterr().out


def test_the_run_directory_is_what_the_record_reads(rig):
    assert run(rig, "oponly", fold=1) == 0
    d = rig["root"] / "A1x_d64_m1_oponly_lr1e-3_dev1_s0"
    for n in ("config.yaml", "commit.txt", "env.txt", "metrics.json", "best.pt", "last.pt", "val_predictions.npz"):
        assert (d / n).is_file(), n
    cfg = yaml.safe_load((d / "config.yaml").read_text())
    assert cfg["variant"] == "oponly" and cfg["task"] == "P8.2" and cfg["decision"] == "DEC-61" and cfg["fold"] == 1 and cfg["kind"] == "dev" and cfg["smoke"] is False
    assert cfg["masked_channel_ids"] == sorted(MON + MIX) and cfg["zero_phase"] is False and cfg["masked_groups"] == ["monitoring", "mixed"]
    assert cfg["masked_channel_names"] == [f"ch{i}" for i in sorted(MON + MIX)] and cfg["limits"] == {"train": None, "val": None}
    fc = cfg["fit_config"]
    assert fc["lr"] == 0.001 and fc["batch_size"] == 16 and fc["seed"] == 0 and fc["precision"] == "bf16" and fc["max_epochs"] == 30 and fc["patience"] == 5
    mj = json.loads((d / "metrics.json").read_text())
    assert 0.0 <= mj["val"]["auroc"] <= 1.0 and mj["epochs_run"] >= 1
    npz = np.load(d / "val_predictions.npz")
    assert npz["master_index"].tolist() == rig["val_ids"]


def test_a_complete_run_is_skipped_and_a_second_variant_does_not_collide(rig, capsys):
    assert run(rig, "mononly") == 0
    first = rig["model"]
    assert run(rig, "mononly") == 0
    assert rig["model"] is first  # no model was built the second time
    assert "complete. Skipped." in capsys.readouterr().out
    assert run(rig, "oponly") == 0
    assert (rig["root"] / "A1x_d64_m1_oponly_lr1e-3_dev0_s0").is_dir() and (rig["root"] / "A1x_d64_m1_mononly_lr1e-3_dev0_s0").is_dir()


def test_a_directory_without_config_is_not_touched(rig, capsys):
    d = rig["root"] / "A1x_d64_m1_oponly_lr1e-3_dev0_s0"
    d.mkdir(parents=True)
    (d / "keep.txt").write_text("x")
    assert run(rig, "oponly") == 1
    assert (d / "keep.txt").read_text() == "x" and "STOP" in capsys.readouterr().out


def test_the_smoke_run_has_its_own_folder_and_cuts_the_data(rig, tmp_path):
    assert run(rig, "oponly", extra=("--smoke",)) == 0
    d = tmp_path / "smoke" / "smoke_A1x_d64_m1_oponly_lr1e-3_dev0_s0"
    cfg = yaml.safe_load((d / "config.yaml").read_text())
    assert cfg["smoke"] is True and cfg["limits"] == {"train": 64, "val": 64} and cfg["n_train"] == 48 and cfg["n_val"] == 24  # fewer flights than the limit: all of them
    assert json.loads((d / "metrics.json").read_text())["epochs_run"] == 1
    assert not (rig["root"] / "A1x_d64_m1_oponly_lr1e-3_dev0_s0").exists()


def test_a_holdout_flight_stops_the_run(rig):
    rig["train_ids"][3] = 9999
    with pytest.raises(PermissionError):
        run(rig, "oponly")
    assert not (rig["root"] / "A1x_d64_m1_oponly_lr1e-3_dev0_s0").exists()


def test_worker_processes_give_the_same_run(rig, tmp_path):
    assert run(rig, "mononly") == 0
    a = json.loads((rig["root"] / "A1x_d64_m1_mononly_lr1e-3_dev0_s0" / "metrics.json").read_text())
    rig["root"] = tmp_path / "runs_workers"
    assert run(rig, "mononly", extra=("--num-workers", "2")) == 0
    b = json.loads((rig["root"] / "A1x_d64_m1_mononly_lr1e-3_dev0_s0" / "metrics.json").read_text())
    assert a["epochs_run"] == b["epochs_run"] and a["best_epoch"] == b["best_epoch"]
    assert a["val"]["auroc"] == pytest.approx(b["val"]["auroc"], abs=1e-9)
    assert [r["train_loss"] for r in a["history"]] == pytest.approx([r["train_loss"] for r in b["history"]], abs=1e-6)
    assert b["fit_config"]["num_workers"] == 2
