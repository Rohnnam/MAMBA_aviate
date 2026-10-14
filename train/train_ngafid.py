"""P3.3. Train one model on one NGAFID fold.

    python -m train.train_ngafid --model A0 --kind dev --fold 0 --seed 0 --batch-size 16

Values (configs/plan_constants.yaml, PLAN 4.2): AdamW, weight decay 0.01, 5% linear warmup then cosine to 0 over
MAX_EPOCHS * steps-per-epoch steps, gradient clip 1.0, bf16 autocast, at most 30 epochs, early stop after 5 epochs
without a better VAL AUROC. The loss is in train/losses.py. The inputs are in train/inputs.py. Metrics: train/metrics.py.

Run directory runs/<run_id>/ (utils/runlog.py): config.yaml, commit.txt, env.txt at the start; metrics.json at the end
(one time). Also last.pt (written after each epoch, atomic), best.pt, val_predictions.npz (best epoch).
A run is resumable: run the same command again. A directory with metrics.json is complete and is skipped.
A crash loses at most the epoch in progress. The order of the flights in epoch e depends only on (seed, e).

Guards: the HOLDOUT is sealed (R14: data.datasets refuses it, and train/checks.py asserts it again); the fold bookkeeping of G3.4 runs
before training. --limit-train and --limit-val cut the flight lists. They are for smoke tests and G3.1 only. Never use them for the 16 runs.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import yaml

from train import inputs as tin
from train import losses as tl
from train import metrics as tm
from utils.runlog import REPO_ROOT, RunLog
from utils.seed import set_seed

CONSTANTS_YAML = REPO_ROOT / "configs" / "plan_constants.yaml"


# ---------------------------------------------------------------------------------------------- config
@dataclass
class FitConfig:
    lr: float
    batch_size: int
    seed: int = 0
    weight_decay: float = 0.01
    warmup_fraction: float = 0.05
    grad_clip: float = 1.0
    max_epochs: int = 30
    patience: int = 5
    precision: str = "bf16"  # "bf16" (autocast) or "fp32"
    w_binary: float = 1.0
    w_issue: float = 1.0
    num_workers: int = 0
    max_steps: int | None = None  # stop after this many optimizer steps (G3.1, G3.3). None: no limit


def load_constants(path=None):
    return yaml.safe_load(Path(path or CONSTANTS_YAML).read_text(encoding="utf-8"))


def config_from_constants(batch_size, seed=0, lr=None, constants=None, **over):
    """FitConfig from configs/plan_constants.yaml. lr None -> the A0 learning rate (PLAN 4.3)."""
    c = constants or load_constants()
    t, a = c["training"], c["architecture"]
    if t["OPTIMIZER"] != "AdamW" or t["SCHEDULE"] != "cosine" or t["TRAIN_PRECISION"] != "bf16 autocast":
        raise ValueError("plan_constants.yaml training values differ from what train_ngafid.py implements. Stop.")
    cfg = FitConfig(
        lr=float(a["A0"]["lr"] if lr is None else lr), batch_size=int(batch_size), seed=int(seed),
        weight_decay=float(t["WEIGHT_DECAY"]), warmup_fraction=float(t["WARMUP_FRACTION"]), grad_clip=float(t["GRAD_CLIP"]),
        max_epochs=int(t["MAX_EPOCHS"]), patience=int(t["EARLY_STOP_PATIENCE"]), precision="bf16",
        w_binary=float(t["LOSS_WEIGHT_BINARY"]), w_issue=float(t["LOSS_WEIGHT_ISSUE"]),
    )
    for k, v in over.items():
        setattr(cfg, k, v)
    return cfg


def lr_factor(step, total_steps, warmup_fraction):
    """Linear warmup over the first ceil(warmup_fraction * total) steps, then cosine to 0 at the last step."""
    warm = max(1, int(math.ceil(warmup_fraction * total_steps)))
    if step < warm:
        return (step + 1) / warm
    progress = (step - warm) / max(1, total_steps - warm)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def autocast(device, precision):
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(precision == "bf16"))


# ---------------------------------------------------------------------------------------------- evaluation
@torch.no_grad()
def evaluate(model, loader, groups, device, cfg):
    """Predictions and mean loss over a loader. Returns a dict of numpy arrays."""
    model.eval()
    prob, issue, yb, yc, mi = [], [], [], [], []
    loss_sum, n = 0.0, 0
    for batch in loader:
        inp = tin.make_inputs(batch, groups, device)
        y_binary, y_class = tin.make_targets(batch, device)
        with autocast(device, cfg.precision):
            out = model(inp)
        loss, _ = tl.fleet_loss(out, y_binary, y_class, cfg.w_binary, cfg.w_issue)
        k = int(y_binary.numel())
        loss_sum += float(loss) * k
        n += k
        prob.append(torch.sigmoid(out["binary_logit"].float()).cpu().numpy())
        if out.get("issue_logits") is not None:
            issue.append(out["issue_logits"].float().cpu().numpy())
        yb.append(batch["y_binary"].numpy())
        yc.append(batch["y_class"].numpy())
        mi.append(batch["master_index"].numpy())
    res = {
        "prob": np.concatenate(prob), "y_binary": np.concatenate(yb), "y_class": np.concatenate(yc),
        "master_index": np.concatenate(mi), "loss": loss_sum / max(1, n),
    }
    res["issue_logits"] = np.concatenate(issue) if issue else None
    return res


# ---------------------------------------------------------------------------------------------- files
def _atomic_save(obj, path):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def write_metrics_once(run_dir, metrics):
    """metrics.json through RunLog.write_metrics (refuses to overwrite). RunLog.write_metrics only needs `.dir`."""
    rl = RunLog.__new__(RunLog)
    rl.dir = Path(run_dir)
    return rl.write_metrics(metrics)


# ---------------------------------------------------------------------------------------------- fit
def fit(model, train_ds, val_ds, groups, cfg: FitConfig, run_dir, device=None, resume=True, on_epoch_end=None, log=print):
    """Train. Resumes from run_dir/last.pt. Returns the metrics dict (also written to metrics.json when the run is complete).

    val_ds None: no evaluation, no early stopping, no metrics.json (used by G3.1 and G3.3 through max_steps).
    on_epoch_end(epoch, history_row): a hook. A test uses it to simulate a crash.
    """
    from data.datasets import make_loader

    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    done = run_dir / "metrics.json"
    if done.exists():
        log(f"{run_dir.name}: complete (metrics.json exists). Skipped.")
        return json.loads(done.read_text(encoding="utf-8"))

    model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps_per_epoch = math.ceil(len(train_ds) / cfg.batch_size)
    total_steps = cfg.max_epochs * steps_per_epoch
    if cfg.max_steps is not None:
        total_steps = min(total_steps, int(cfg.max_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, total_steps, cfg.warmup_fraction))

    st = {"epoch": 0, "step": 0, "best_auroc": -math.inf, "best_epoch": 0, "bad": 0, "history": [], "best_metrics": None}
    last_pt, best_pt = run_dir / "last.pt", run_dir / "best.pt"
    if resume and last_pt.exists():
        ck = torch.load(last_pt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        st = ck["state"]
        log(f"{run_dir.name}: resumed after epoch {st['epoch']} (step {st['step']}).")

    val_loader = make_loader(val_ds, cfg.batch_size, shuffle=False, num_workers=cfg.num_workers) if val_ds is not None else None
    step_losses = []
    stop = None
    t_run = time.time()
    peak_mb = 0.0
    while st["epoch"] < cfg.max_epochs:
        if st["bad"] >= cfg.patience:
            stop = "early_stop"
            break
        if cfg.max_steps is not None and st["step"] >= cfg.max_steps:
            stop = "max_steps"
            break
        epoch = st["epoch"]
        model.train()
        loader = make_loader(train_ds, cfg.batch_size, shuffle=True, seed=cfg.seed * 100003 + epoch, num_workers=cfg.num_workers)
        t0 = time.time()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        sum_loss, sum_gn, nb = 0.0, 0.0, 0
        for batch in loader:
            inp = tin.make_inputs(batch, groups, device)
            y_binary, y_class = tin.make_targets(batch, device)
            with autocast(device, cfg.precision):
                out = model(inp)
            loss, _ = tl.fleet_loss(out, y_binary, y_class, cfg.w_binary, cfg.w_issue)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"loss is {float(loss.detach())} at step {st['step']} (epoch {epoch}). Stop.")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
            opt.step()
            sched.step()
            st["step"] += 1
            nb += 1
            sum_loss += float(loss.detach())
            sum_gn += float(gn)
            step_losses.append(float(loss.detach()))
            if cfg.max_steps is not None and st["step"] >= cfg.max_steps:
                break
        row = {
            "epoch": epoch + 1, "steps": st["step"], "train_loss": sum_loss / max(1, nb), "grad_norm_mean": sum_gn / max(1, nb),
            "lr_end": opt.param_groups[0]["lr"], "train_seconds": time.time() - t0,
        }
        if device.type == "cuda":
            peak_mb = max(peak_mb, torch.cuda.max_memory_allocated(device) / 2**20)
            row["peak_gpu_mb"] = torch.cuda.max_memory_allocated(device) / 2**20
        st["epoch"] = epoch + 1
        if val_loader is not None:
            ev = evaluate(model, val_loader, groups, device, cfg)
            m = tm.all_metrics(ev["y_binary"], ev["prob"], ev["y_class"], ev["issue_logits"])
            row["val_loss"] = ev["loss"]
            row.update({f"val_{k}": v for k, v in m.items() if k in ("auroc", "balanced_accuracy", "f1", "macro_f1")})
            a = m["auroc"]
            a = -math.inf if (a is None or math.isnan(a)) else a
            if a > st["best_auroc"]:
                st.update(best_auroc=a, best_epoch=st["epoch"], bad=0, best_metrics=m)
                _atomic_save(model.state_dict(), best_pt)
                np.savez(run_dir / "val_predictions.npz", **{k: v for k, v in ev.items() if v is not None and k != "loss"})
            else:
                st["bad"] += 1
        row["seconds"] = time.time() - t0  # training and evaluation of this epoch
        st["history"].append(row)
        _atomic_save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "state": st}, last_pt)
        log(f"{run_dir.name}: " + " ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))
        if on_epoch_end is not None:
            on_epoch_end(st["epoch"], row)
    if stop is None:
        stop = "max_epochs" if st["epoch"] >= cfg.max_epochs else "max_steps"
    if cfg.max_steps is not None and st["step"] >= cfg.max_steps and stop == "max_epochs":
        stop = "max_steps"

    seconds = sum(r["seconds"] for r in st["history"])
    result = {
        "run_dir": run_dir.name, "fit_config": asdict(cfg), "n_params": int(sum(p.numel() for p in model.parameters())),
        "epochs_run": st["epoch"], "steps": st["step"], "best_epoch": st["best_epoch"], "stop_reason": stop,
        "val": st["best_metrics"], "history": st["history"], "run_seconds": seconds, "train_gpu_hours": seconds / 3600.0,
        "peak_gpu_mb": max([r.get("peak_gpu_mb", 0.0) for r in st["history"]] + [peak_mb]),
    }
    if val_loader is not None:
        write_metrics_once(run_dir, result)
    result["step_losses"] = step_losses  # in memory only
    return result


# ---------------------------------------------------------------------------------------------- command line
def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--kind", required=True, choices=["dev", "random"])
    ap.add_argument("--fold", required=True, type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", required=True, type=int)
    ap.add_argument("--lr", type=float, default=None, help="default: the A0 learning rate of PLAN 4.3")
    ap.add_argument("--max-epochs", type=int, default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--runs-root", default="runs")
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--backend", default="auto", choices=["auto", "fused", "ref"])
    ap.add_argument("--limit-train", type=int, default=None, help="smoke tests and G3.1 only")
    ap.add_argument("--limit-val", type=int, default=None, help="smoke tests only")
    return ap


def main(argv=None):
    from data import ngafid as ng
    from data.datasets import channel_groups, fold_datasets
    from models.registry import build_model
    from train.checks import assert_no_holdout, check_fold

    args = build_parser().parse_args(argv)
    run_id = args.run_id or f"{args.model}_{args.kind}{args.fold}_s{args.seed}"
    root = Path(args.runs_root)
    root = root if root.is_absolute() else REPO_ROOT / root
    run_dir = root / run_id
    if (run_dir / "metrics.json").exists():
        print(f"{run_id}: complete. Skipped.")
        return 0
    if run_dir.exists() and not (run_dir / "config.yaml").exists():
        print(f"STOP: {run_dir} exists but has no config.yaml. I do not delete it. Remove it by hand or use another --run-id.")
        return 1

    store = ng.NgafidStore()
    check = check_fold(store, args.kind, args.fold)  # G3.4 bookkeeping, before any training
    groups = channel_groups(store)
    tr, va = fold_datasets(store, args.kind, args.fold)
    if args.limit_train:
        tr.ids = tr.ids[: args.limit_train]
    if args.limit_val:
        va.ids = va.ids[: args.limit_val]
    assert_no_holdout(tr.ids, store)
    assert_no_holdout(va.ids, store)

    over = {"num_workers": args.num_workers, "max_steps": args.max_steps}
    if args.max_epochs is not None:
        over["max_epochs"] = args.max_epochs
    cfg = config_from_constants(args.batch_size, args.seed, args.lr, **over)
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    set_seed(args.seed)
    model = build_model(args.model, {g: len(ix) for g, ix in groups.items()}, backend=args.backend)
    if not (run_dir / "config.yaml").exists():
        RunLog(run_id, {
            "task": "P3.3", "model": args.model, "kind": args.kind, "fold": args.fold, "fit_config": asdict(cfg),
            "model_config": getattr(model, "config", None), "n_train": len(tr), "n_val": len(va),
            "limits": {"train": args.limit_train, "val": args.limit_val}, "g3_4": check, "device": str(device),
        }, root=root)
    res = fit(model, tr, va, groups, cfg, run_dir, device=device)
    res.pop("step_losses", None)
    print(json.dumps({k: res[k] for k in ("epochs_run", "best_epoch", "stop_reason", "val", "train_gpu_hours", "peak_gpu_mb")}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
