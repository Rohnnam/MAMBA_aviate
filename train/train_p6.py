"""P6.1, P6.2 (DEC-50 c). Train F1 (time shortcut) or F2 (context only) on N-CMAPSS DS02.

    python -m train.train_p6 --model f1 --seed 0 --batch-size 16
    python -m train.train_p6 --model f2 --seed 0 --batch-size 16

The settings are those of the F*-N runs (DEC-47): the same fit_rul, the same FitConfig, learning rate of F* (configs/model_fstar.yaml), early stop on the VAL RMSE,
y_mean and y_std from the TRAIN Y. The data are models.p6_models.P6Dataset. The EVAL units are NOT read here (R15): there is no final evaluation.
They are read once by audit/extract.py (P6B). Run files as in P5: runs/<run_id>/config.yaml, commit.txt, env.txt, last.pt, best.pt, val_predictions.npz, metrics.json.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from data import ncmapss as nc
from data.datasets import make_loader, ncmapss_stats  # noqa: F401  (make_loader: the loader picks the N-CMAPSS collate for P6Dataset)
from models.ncmapss_models import learning_rate
from models.p6_models import EXPECTED_PARAMS, LABEL, N_HEALTH, RUN_PREFIX, VARIANTS, P6Dataset, build_p6_model, c_max_of
from train.train_ncmapss import check_g54, fit_rul, y_statistics
from train.train_ngafid import config_from_constants
from utils.runlog import REPO_ROOT, RunLog
from utils.seed import set_seed

TASK = {"f1": "P6.1", "f2": "P6.2"}


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, choices=list(VARIANTS), help="f1 = time shortcut, f2 = context only")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", required=True, type=int)
    ap.add_argument("--max-epochs", type=int, default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--runs-root", default="runs")
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--backend", default="auto", choices=["auto", "fused", "ref"])
    ap.add_argument("--limit-train", type=int, default=None, help="smoke tests only")
    ap.add_argument("--limit-val", type=int, default=None, help="smoke tests only")
    return ap


def main(argv=None, store=None, stats_path=None, stats=None):
    args = build_parser().parse_args(argv)
    store = store or nc.NcmapssStore()
    subset = str(store.splits["subset"]).lower()
    run_id = args.run_id or f"{RUN_PREFIX[args.model]}_{subset}_s{args.seed}"
    root = Path(args.runs_root)
    root = root if root.is_absolute() else REPO_ROOT / root
    run_dir = root / run_id
    if run_dir.exists() and not (run_dir / "config.yaml").exists():
        print(f"STOP: {run_dir} exists but has no config.yaml. I do not delete it. Remove it by hand or use another --run-id.")
        return 1

    g54 = check_g54(store)
    stats = stats or ncmapss_stats(store, stats_path)
    tr = P6Dataset(store, "train", stats["mean"], stats["std"], args.model)
    va = P6Dataset(store, "val", stats["mean"], stats["std"], args.model)
    if args.limit_train:
        tr.index = tr.index[: args.limit_train]
    if args.limit_val:
        va.index = va.index[: args.limit_val]

    over = {"num_workers": args.num_workers, "max_steps": args.max_steps}
    if args.max_epochs is not None:
        over["max_epochs"] = args.max_epochs
    lr = learning_rate("fstar")
    cfg = config_from_constants(args.batch_size, args.seed, lr, **over)
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    y_mean, y_std = y_statistics(store, tr.index)
    set_seed(args.seed)
    model = build_p6_model(args.model, y_mean, y_std, backend=args.backend)
    if model.n_params != EXPECTED_PARAMS[args.model]:
        print(f"STOP: {LABEL[args.model]} has {model.n_params} parameters. DEC-50 expects {EXPECTED_PARAMS[args.model]}.")
        return 1
    if not (run_dir / "config.yaml").exists():
        RunLog(run_id, {
            "task": TASK[args.model], "decision": "DEC-50 (c)", "model": LABEL[args.model], "subset": subset, "seed": args.seed, "fit_config": asdict(cfg),
            "note": "RUL regression as F*-N (DEC-47). The EVAL units are not read by this run (R15).",
            "health_channels": N_HEALTH[args.model], "c_max": c_max_of(store),
            "model_config": model.config, "n_params": model.n_params, "n_train": len(tr), "n_val": len(va), "n_eval": int(store.indices("eval").size),
            "y_mean": y_mean, "y_std": y_std, "units": {s: store.units(s) for s in ("train", "val", "eval")}, "g5_4": g54,
            "limits": {"train": args.limit_train, "val": args.limit_val}, "device": str(device),
        }, root=root)
    res = fit_rul(model, tr, va, cfg, run_dir, device=device)
    summary = {k: res[k] for k in ("epochs_run", "best_epoch", "stop_reason", "val", "train_gpu_hours", "peak_gpu_mb", "n_params")}
    print(json.dumps(summary, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
