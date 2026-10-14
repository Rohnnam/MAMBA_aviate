"""G3.1. Overfit check (PLAN P3): A0 gets at least 0.95 binary training accuracy on 64 DEV flights in 300 steps.

    python -m train.g31_overfit      # writes docs/results/G3_1_overfit.json, run directory runs/G3_1_overfit_A0

The 64 flights: numpy default_rng(0) draws 64 of the TRAIN flights of DEV fold 0 (sorted ids). The model is A0 from the registry (A0 values of
PLAN 4.3: lr 1e-3, no change). Training: the loop of train/train_ngafid.py for exactly 300 optimizer steps (warmup and cosine over 300 steps),
batch size of A0 (DEC-26), bf16 autocast, no validation set. Accuracy: probability >= 0.5 against y_binary on the same 64 flights, eval mode.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from train import train_ngafid as tt
from train.batch_sizes import batch_size_for
from utils.runlog import REPO_ROOT, RunLog
from utils.seed import set_seed

THRESHOLD = 0.95
N_FLIGHTS = 64
STEPS = 300


def pick_flights(ids, n=N_FLIGHTS, seed=0):
    ids = sorted(int(i) for i in ids)
    if len(ids) < n:
        raise ValueError(f"only {len(ids)} flights, {n} needed")
    rng = np.random.default_rng(seed)
    return sorted(int(i) for i in rng.choice(ids, size=n, replace=False))


def overfit(model, ds, groups, cfg, run_dir, device):
    """Train for cfg.max_steps steps on ds, then return (accuracy, fit result, n_positive)."""
    from data.datasets import make_loader

    res = tt.fit(model, ds, None, groups, cfg, run_dir, device=device)
    loader = make_loader(ds, cfg.batch_size, shuffle=False)
    ev = tt.evaluate(model, loader, groups, torch.device(device), cfg)
    acc = float(((ev["prob"] >= 0.5).astype(int) == ev["y_binary"]).mean())
    return acc, res, int(ev["y_binary"].sum())


def run(out="docs/results/G3_1_overfit.json", device="auto"):
    from data import ngafid as ng
    from data.datasets import channel_groups, fold_datasets
    from models.registry import build_model
    from train.checks import assert_no_holdout, check_fold

    dev = torch.device("cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device))
    store = ng.NgafidStore()
    check_fold(store, "dev", 0)
    groups = channel_groups(store)
    tr, _ = fold_datasets(store, "dev", 0)
    tr.ids = pick_flights(tr.ids)
    assert_no_holdout(tr.ids, store)
    bs = batch_size_for("A0")
    cfg = tt.config_from_constants(bs, seed=0, max_steps=STEPS, max_epochs=STEPS)
    run_id = "G3_1_overfit_A0"
    log = RunLog(run_id, {"task": "G3.1", "model": "A0", "flights": tr.ids, "fit_config": cfg.__dict__, "device": str(dev)}, root="runs")
    set_seed(0)
    model = build_model("A0", {g: len(ix) for g, ix in groups.items()}, backend="auto")
    acc, res, n_pos = overfit(model, tr, groups, cfg, log.dir, dev)
    result = {
        "check": "G3.1", "rule": f"binary training accuracy >= {THRESHOLD} on {N_FLIGHTS} DEV flights in {STEPS} steps",
        "n_flights": len(tr), "n_positive": n_pos, "steps": res["steps"], "batch_size": bs, "train_accuracy": acc,
        "pass": bool(acc >= THRESHOLD and res["steps"] == STEPS), "final_train_loss": res["step_losses"][-1],
        "first_train_loss": res["step_losses"][0], "seconds": sum(r["seconds"] for r in res["history"]), "run_dir": run_id,
        "flights": tr.ids,
    }
    log.write_metrics({k: v for k, v in result.items() if k != "flights"})
    path = Path(out)
    path = path if path.is_absolute() else REPO_ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"G3.1: train accuracy {acc:.4f} on {len(tr)} flights ({n_pos} before), {res['steps']} steps, {result['seconds']:.0f} s. {'PASS' if result['pass'] else 'FAIL'}")
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="docs/results/G3_1_overfit.json")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args(argv)
    return 0 if run(a.out, a.device)["pass"] else 3


if __name__ == "__main__":
    sys.exit(main())
