"""P6.1, P6.2. train.train_p6.main on the synthetic file: it trains, it writes the run files, and it does not read the EVAL units (R15)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pytest

import train.train_p6 as tp
from data import datasets
from p6_synth import make_store


@pytest.mark.parametrize("variant", ["f1", "f2"])
def test_smoke_run_and_no_eval_read(tmp_path, variant, monkeypatch):
    store, stats = make_store(tmp_path / "data")
    seen_splits = []
    orig = datasets.NcmapssDataset.__init__

    def spy(self, store_, split, mean, std, eval_ok=False):
        seen_splits.append((split, eval_ok))
        orig(self, store_, split, mean, std, eval_ok=eval_ok)

    monkeypatch.setattr(datasets.NcmapssDataset, "__init__", spy)
    runs = tmp_path / "runs"
    rc = tp.main(["--model", variant, "--seed", "0", "--batch-size", "4", "--max-epochs", "2", "--max-steps", "6", "--runs-root", str(runs),
                  "--device", "cpu", "--backend", "ref"], store=store, stats=stats)
    assert rc == 0
    run = runs / f"{tp.RUN_PREFIX[variant]}_ds02_s0"
    for name in ("config.yaml", "commit.txt", "env.txt", "last.pt", "best.pt", "val_predictions.npz", "metrics.json"):
        assert (run / name).exists(), name
    assert not (run / "eval_metrics.json").exists() and not (run / "eval_predictions.npz").exists()
    assert {s for s, _ in seen_splits} == {"train", "val"} and not any(ok for _, ok in seen_splits)
