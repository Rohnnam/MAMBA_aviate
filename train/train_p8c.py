"""P8.9. Train one instance of the induced-failure suite (Table P8-B) on NGAFID DEV fold 0 (DEC-62).

    python -m train.train_p8c --instance F5a                # one of F5a F5b F5c F6 F7a F7b F7c; fold 0, seed 0
    python -m train.train_p8c --instance F7a --smoke        # 64 TRAIN flights, 64 VAL flights, one epoch, runs/_p8_smoke/. Tests the whole path. Not a result.

The model, the optimizer, the schedule, the loss, the early stop and the fit function are those of F* (configs/model_fstar.yaml, train/train_ngafid.py
unchanged): A1x_d64_m1, learning rate and batch size of the file, seed 0, AdamW, bf16 autocast, at most 30 epochs, early stop after 5 epochs without a better
VAL AUROC. Only the data differ: the planted condition of the instance (audit/p8_suite.py) is applied to the TRAIN part and to the VAL part ("VAL with"). The VAL
AUROC that stops the run is the AUROC on the VAL "with" set.

Run directory: runs/<model>_<instance>_lr<lr>_dev0_s0/ (utils/runlog.py), e.g. runs/A1x_d64_m1_f5a_lr1e-3_dev0_s0/: config.yaml (with the numbers of the planting),
commit.txt, env.txt at the start; last.pt after each epoch, best.pt, val_predictions.npz; metrics.json at the end. A run resumes when the command is run again.
A directory with metrics.json is complete.

Checks before the first step: (1) 8 before- and 8 after-flights of the TRAIN part and of the VAL part are loaded with and without the instance and compared
(audit.p8_suite.verify_plant): only the planted channel of before-flights changed, by the expected amount (F6: only the flights that stay, none that the rule
removes). (2) The bookkeeping check of G3.4 and assert_no_holdout run before any training (R14: the HOLDOUT is sealed).
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from audit import p8_suite as su
from audit.p8_model import fstar_spec
from train.train_p8 import KIND, SMOKE_ROOT, run_id

DEC = su.DEC
TASK = "P8.9"


def run_id_of(spec, instance, fold=su.FOLD, seed=su.SEED, smoke=False):
    """A1x_d64_m1_f5a_lr1e-3_dev0_s0 (and 'smoke_' in front for the smoke run). Same pattern as the control runs of DEC-61."""
    return run_id(spec, str(instance).lower(), fold, seed, KIND, smoke)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--instance", required=True, choices=list(su.ORDER))
    ap.add_argument("--fold", type=int, default=su.FOLD, help="the PLAN says fold 0 (P8.9)")
    ap.add_argument("--seed", type=int, default=su.SEED)
    ap.add_argument("--runs-root", default="runs")
    ap.add_argument("--num-workers", type=int, default=0, help="batch loading processes. The order and the content of the batches do not depend on it")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--backend", default="auto", choices=["auto", "fused", "ref"])
    ap.add_argument("--smoke", action="store_true", help=f"{su.SMOKE_TRAIN} TRAIN flights, {su.SMOKE_VAL} VAL flights, one epoch, in {SMOKE_ROOT}. Not a result")
    return ap


def main(argv=None):
    import torch

    from data import ngafid as ng
    from data.datasets import channel_groups, make_loader
    from models.registry import build_model
    from train.checks import assert_no_holdout, check_fold
    from train.train_ngafid import config_from_constants, fit
    from utils.runlog import REPO_ROOT, RunLog
    from utils.seed import set_seed

    import models.grid  # noqa: F401  registers the grid names in models.registry

    args = build_parser().parse_args(argv)
    spec_f = fstar_spec(REPO_ROOT)
    inst = su.spec_of(args.instance)
    rid = run_id_of(spec_f, args.instance, args.fold, args.seed, args.smoke)
    root = Path(SMOKE_ROOT if args.smoke else args.runs_root)
    root = root if root.is_absolute() else REPO_ROOT / root
    run_dir = root / rid
    if (run_dir / "metrics.json").exists():
        print(f"{rid}: complete. Skipped.")
        return 0
    if run_dir.exists() and not (run_dir / "config.yaml").exists():
        print(f"STOP: {run_dir} exists but has no config.yaml. I do not delete it. Remove it by hand or use another --runs-root.")
        return 1

    store = ng.NgafidStore()
    check = check_fold(store, KIND, args.fold)  # G3.4 bookkeeping, before any training
    groups = channel_groups(store)
    ctx = su.load_context(store, REPO_ROOT, args.fold)
    assert_no_holdout(ctx["train"].ids, store)
    assert_no_holdout(ctx["val"].ids, store)
    tr, va = su.datasets_for(inst, ctx, su.SMOKE_TRAIN if args.smoke else None, su.SMOKE_VAL if args.smoke else None)
    assert_no_holdout(tr.ids, store)
    assert_no_holdout(va.ids, store)
    n_tr = su.verify_plant(inst, ctx, ctx["train"], tr, limit=su.SMOKE_TRAIN if args.smoke else None)
    n_va = su.verify_plant(inst, ctx, ctx["val"], va, limit=su.SMOKE_VAL if args.smoke else None)
    first = next(iter(make_loader(tr, min(int(spec_f["batch_size"]), len(tr)), shuffle=False, num_workers=0)))
    if tuple(first["x"].shape[-1:]) != (len(ctx["channels"]),):
        raise AssertionError("the first batch has another number of channels than the channel file")
    desc = su.describe(inst, ctx)
    print(f"{rid}: input checks passed ({n_tr} TRAIN flights, {n_va} VAL flights). Planted: {json.dumps(desc, sort_keys=True)}", flush=True)
    print(f"{rid}: TRAIN {len(tr)} flights, VAL {len(va)} flights", flush=True)

    over = {"num_workers": args.num_workers}
    if args.smoke:
        over["max_epochs"] = 1
    cfg = config_from_constants(int(spec_f["batch_size"]), args.seed, float(spec_f["lr"]), **over)
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    set_seed(args.seed)
    model = build_model(spec_f["model"], {g: len(ix) for g, ix in groups.items()}, backend=args.backend)
    if not (run_dir / "config.yaml").exists():
        RunLog(rid, {
            "task": TASK, "decision": DEC, "model": spec_f["model"], "instance": inst["id"], "variant": inst["id"].lower(), "kind": KIND, "fold": args.fold,
            "smoke": bool(args.smoke), "fit_config": asdict(cfg), "model_config": getattr(model, "config", None), "n_train": len(tr), "n_val": len(va),
            "planted": desc, "expected_if_reliant": inst["expected"], "counts": su.counts(inst, ctx),
            "limits": {"train": su.SMOKE_TRAIN if args.smoke else None, "val": su.SMOKE_VAL if args.smoke else None}, "g3_4": check, "device": str(device),
        }, root=root)
    res = fit(model, tr, va, groups, cfg, run_dir, device=device)
    res.pop("step_losses", None)
    print(json.dumps({k: res[k] for k in ("epochs_run", "best_epoch", "stop_reason", "val", "train_gpu_hours", "peak_gpu_mb")}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
