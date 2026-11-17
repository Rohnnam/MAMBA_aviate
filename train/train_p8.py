"""P8.2, P8.3. Train one control model on one NGAFID DEV fold (DEC-61).

    python -m train.train_p8 --variant oponly  --fold 0          # P8.2, the operational-only model
    python -m train.train_p8 --variant mononly --fold 0          # P8.3, the monitoring-only model
    python -m train.train_p8 --variant oponly  --fold 0 --smoke  # 64 TRAIN flights, 64 VAL flights, one epoch, runs/_p8_smoke/. Tests the whole path. Not a result.

The model, the optimizer, the schedule, the loss, the early stop and the fit function are those of F* (configs/model_fstar.yaml, train/train_ngafid.py
unchanged): A1x_d64_m1, learning rate and batch size of the file, seed 0, AdamW, bf16 autocast, at most 30 epochs, early stop after 5 epochs without a better VAL
AUROC. Only the input differs. A flight is changed after the normal loading (forward fill, z-score with the TRAIN statistics of the fold), in the TRAIN part and in
the VAL part:
    oponly   the channels of the groups monitoring and mixed: x = 0 and miss = True at every step.                               (P8.2)
    mononly  the channels of the group operational: x = 0 and miss = True at every step, and the phase = 0 at every step.        (P8.3)
F* does not read the phase (no phase-delta), so the constant phase changes nothing in the model. It is set so that the input is what the PLAN says.

Run directory: runs/<model>_<variant>_lr<lr>_dev<fold>_s<seed>/ (utils/runlog.py): config.yaml (with the masked channel ids), commit.txt, env.txt at the start;
last.pt after each epoch, best.pt, val_predictions.npz; metrics.json at the end. A run resumes when the command is run again. A directory with metrics.json is complete.

Checks before the first step: (1) 8 flights of the TRAIN part and 8 of the VAL part are compared with the unchanged flights: every channel that is not masked is
equal, every masked channel is 0 and missing, the labels are equal; (2) the first batch is split into the groups of the model and the same is checked on the tensors.
The HOLDOUT is sealed (R14): fold_datasets refuses it, and assert_no_holdout and the bookkeeping check of G3.4 run before any training.
"""
from __future__ import annotations

import argparse
import functools
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from audit.p8_model import fstar_spec, lr_tag
from audit.p8_plant import TransformedDataset, mask_channels

DEC = "DEC-61"
KIND = "dev"
SMOKE_ROOT = "runs/_p8_smoke"
SMOKE_TRAIN, SMOKE_VAL = 64, 64
# variant -> the groups whose channels are masked, whether the phase is set to 0, the PLAN task
VARIANTS = {
    "oponly": {"mask_groups": ("monitoring", "mixed"), "zero_phase": False, "task": "P8.2"},
    "mononly": {"mask_groups": ("operational",), "zero_phase": True, "task": "P8.3"},
}
GROUP_ORDER = ("operational", "monitoring", "mixed")


def _ids_of(group):
    return [int(i) for i in (group.tolist() if hasattr(group, "tolist") else group)]


def mask_channel_ids(variant, groups):
    """Sorted channel indices that the variant masks. groups: {group name: channel indices} (data.datasets.channel_groups)."""
    if variant not in VARIANTS:
        raise KeyError(f"unknown variant {variant!r}. Known: {sorted(VARIANTS)}")
    ids = sorted(i for g in VARIANTS[variant]["mask_groups"] for i in _ids_of(groups[g]))
    if not ids:
        raise ValueError(f"variant {variant!r} masks no channel")
    return ids


def kept_channel_ids(variant, groups):
    masked = set(mask_channel_ids(variant, groups))
    return sorted(i for g in groups for i in _ids_of(groups[g]) if i not in masked)


def control_fn(variant, groups):
    """The function that turns one dataset item into the item of the variant. Picklable (functools.partial of a module function)."""
    return functools.partial(mask_channels, channels=tuple(mask_channel_ids(variant, groups)), zero_phase=bool(VARIANTS[variant]["zero_phase"]))


def run_id(spec, variant, fold, seed=0, kind=KIND, smoke=False):
    rid = f"{spec['model']}_{variant}_lr{lr_tag(spec['lr'])}_{kind}{int(fold)}_s{int(seed)}"
    return "smoke_" + rid if smoke else rid


# ---------------------------------------------------------------------------------------------- checks
def _sample(ids, n):
    ids = list(ids)
    if len(ids) <= n:
        return ids
    step = len(ids) / float(n)
    return [ids[int(i * step)] for i in range(n)]


def verify_transform(base, wrapped, variant, groups, n=8):
    """The wrapped dataset equals the base dataset except in the masked channels (and in the phase for the variants that set it). AssertionError otherwise.

    base, wrapped: objects with .ids and .item(mi). Returns the number of flights compared.
    """
    v = VARIANTS[variant]
    masked = mask_channel_ids(variant, groups)
    kept = kept_channel_ids(variant, groups)
    if not kept:
        raise AssertionError("no channel is kept")
    seen_signal = False
    ids = _sample(wrapped.ids, n)
    if not ids:
        raise AssertionError("no flight to compare")
    for mi in ids:
        a, b = base.item(mi), wrapped.item(mi)
        if set(a) != set(b):
            raise AssertionError(f"flight {mi}: the keys differ")
        for k in ("y_binary", "y_class", "master_index", "fold"):
            if int(a[k]) != int(b[k]):
                raise AssertionError(f"flight {mi}: {k} changed")
        if a["x"].shape != b["x"].shape or a["miss"].shape != b["miss"].shape:
            raise AssertionError(f"flight {mi}: a shape changed")
        if not np.array_equal(a["x"][:, kept], b["x"][:, kept]):
            raise AssertionError(f"flight {mi}: a kept channel changed in x")
        if not np.array_equal(a["miss"][:, kept], b["miss"][:, kept]):
            raise AssertionError(f"flight {mi}: a kept channel changed in miss")
        if bool((b["x"][:, masked] != 0).any()):
            raise AssertionError(f"flight {mi}: a masked channel is not 0")
        if not bool(b["miss"][:, masked].all()):
            raise AssertionError(f"flight {mi}: a masked channel is not missing at every step")
        if v["zero_phase"]:
            if bool((b["phase"] != 0).any()):
                raise AssertionError(f"flight {mi}: the phase is not 0")
        elif not np.array_equal(a["phase"], b["phase"]):
            raise AssertionError(f"flight {mi}: the phase changed")
        seen_signal = seen_signal or bool((b["x"][:, kept] != 0).any())
    if not seen_signal:
        raise AssertionError("all kept channels are 0 in the compared flights")
    return len(ids)


def check_control_batch(batch, groups, variant):
    """The same check on a collated batch, after the split into the groups of the model. Padded steps are not looked at."""
    from data.datasets import split_channels

    v = VARIANTS[variant]
    inp = split_channels(batch, groups)
    lm = batch["length_mask"]
    kept_signal = False
    for g in groups:
        x, m = inp[f"x_{g}"], inp[f"m_{g}"]
        if g in v["mask_groups"]:
            if bool((x[lm] != 0).any()):
                raise AssertionError(f"batch: group {g} has a value that is not 0")
            if not bool(m[lm].all()):
                raise AssertionError(f"batch: group {g} has a step that is not marked missing")
        else:
            kept_signal = kept_signal or bool((x[lm] != 0).any())
    if not kept_signal:
        raise AssertionError("batch: every kept group is 0")
    if v["zero_phase"] and bool((batch["phase"][lm] != 0).any()):
        raise AssertionError("batch: the phase is not 0")
    return True


# ---------------------------------------------------------------------------------------------- command line
def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--variant", required=True, choices=sorted(VARIANTS))
    ap.add_argument("--fold", required=True, type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--runs-root", default="runs")
    ap.add_argument("--num-workers", type=int, default=0, help="batch loading processes. The order and the content of the batches do not depend on it")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--backend", default="auto", choices=["auto", "fused", "ref"])
    ap.add_argument("--smoke", action="store_true", help=f"64 TRAIN flights, 64 VAL flights, one epoch, in {SMOKE_ROOT}. Not a result")
    return ap


def main(argv=None):
    import torch

    from data import ngafid as ng
    from data.datasets import channel_groups, fold_datasets
    from models.registry import build_model
    from train.checks import assert_no_holdout, check_fold
    from train.train_ngafid import config_from_constants, fit
    from utils.runlog import REPO_ROOT, RunLog
    from utils.seed import set_seed

    import models.grid  # noqa: F401  registers the grid names in models.registry

    args = build_parser().parse_args(argv)
    spec = fstar_spec(REPO_ROOT)
    rid = run_id(spec, args.variant, args.fold, args.seed, KIND, args.smoke)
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
    tr0, va0 = fold_datasets(store, KIND, args.fold)
    if args.smoke:
        tr0.ids = tr0.ids[:SMOKE_TRAIN]
        va0.ids = va0.ids[:SMOKE_VAL]
    assert_no_holdout(tr0.ids, store)
    assert_no_holdout(va0.ids, store)
    fn = control_fn(args.variant, groups)
    tr, va = TransformedDataset(tr0, fn), TransformedDataset(va0, fn)
    n_tr = verify_transform(tr0, tr, args.variant, groups)
    n_va = verify_transform(va0, va, args.variant, groups)
    from data.datasets import make_loader

    first = next(iter(make_loader(tr, min(int(spec["batch_size"]), len(tr)), shuffle=False, num_workers=0)))
    check_control_batch(first, groups, args.variant)
    print(f"{rid}: input checks passed ({n_tr} TRAIN flights, {n_va} VAL flights, one batch). Masked channels: {mask_channel_ids(args.variant, groups)}", flush=True)

    over = {"num_workers": args.num_workers}
    if args.smoke:
        over["max_epochs"] = 1
    cfg = config_from_constants(int(spec["batch_size"]), args.seed, float(spec["lr"]), **over)
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    set_seed(args.seed)
    model = build_model(spec["model"], {g: len(ix) for g, ix in groups.items()}, backend=args.backend)
    if not (run_dir / "config.yaml").exists():
        names = {int(i): n for i, n in enumerate(getattr(store, "channels", []))}
        v = VARIANTS[args.variant]
        RunLog(rid, {
            "task": v["task"], "decision": DEC, "model": spec["model"], "variant": args.variant, "kind": KIND, "fold": args.fold, "smoke": bool(args.smoke),
            "fit_config": asdict(cfg), "model_config": getattr(model, "config", None), "n_train": len(tr), "n_val": len(va),
            "masked_groups": list(v["mask_groups"]), "masked_channel_ids": mask_channel_ids(args.variant, groups),
            "masked_channel_names": [names.get(i) for i in mask_channel_ids(args.variant, groups)], "zero_phase": bool(v["zero_phase"]),
            "limits": {"train": SMOKE_TRAIN if args.smoke else None, "val": SMOKE_VAL if args.smoke else None}, "g3_4": check, "device": str(device),
        }, root=root)
    res = fit(model, tr, va, groups, cfg, run_dir, device=device)
    res.pop("step_losses", None)
    print(json.dumps({k: res[k] for k in ("epochs_run", "best_epoch", "stop_reason", "val", "train_gpu_hours", "peak_gpu_mb")}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
