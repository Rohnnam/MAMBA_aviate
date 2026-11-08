"""P5.9. Train one N-CMAPSS model: RUL regression. (PLAN P5.9 to P5.11; the models are in models/ncmapss_models.py.)

    python -m train.train_ncmapss --model fstar --seed 0 --batch-size 16        # F*-N
    python -m train.train_ncmapss --model a0    --seed 0 --batch-size 16        # A0-N

What is the same as train/train_ngafid.py (locked, imported from there): AdamW, weight decay 0.01, 5 % linear warmup then cosine to 0, gradient clip 1.0, bf16 autocast,
at most 30 epochs, patience 5, the same resume logic (last.pt after each epoch), the same run files (config.yaml, commit.txt, env.txt, metrics.json one time).
What is different, by PLAN P5.9:
  - the task is RUL regression: the loss is the MSE on the raw Y (cycles), with no cap on Y;
  - the early stop is on the VAL-unit RMSE (lower is better), not on the AUROC;
  - phase-delta is off (PLAN D19);
  - the data are the segments of data/datasets.NcmapssDataset: one segment is one flight cycle of one engine, 10-to-1 block mean, z-scored with the TRAIN-unit statistics.
The epoch order depends only on (seed, epoch), as in P3.

R15: the EVAL units (the official test units) are read ONLY by `final_eval`, once, after the run is finished (metrics.json exists), with the checkpoint of the best VAL epoch.
Nothing in the fit reads them, and they do not select anything. `final_eval` writes eval_metrics.json and eval_predictions.npz one time and refuses to overwrite them.

Run directory runs/<run_id>/: config.yaml, commit.txt, env.txt (start); last.pt (each epoch), best.pt, val_predictions.npz (best epoch); metrics.json (end, one time);
eval_metrics.json, eval_predictions.npz (after metrics.json, one time).

NASA score (PHM08): for d = predicted RUL - true RUL, s = exp(-d/13) - 1 if d < 0 (early), exp(d/10) - 1 if d >= 0 (late). Summed over the segments (cycles). A late prediction costs more.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from data import ncmapss as nc
from data.datasets import NcmapssDataset, make_loader, ncmapss_stats
from models.ncmapss_models import KIND_LABEL, KINDS, N_W, N_XS, THETA_NAMES, XV_NAMES, build_rul_model, learning_rate, ncmapss_inputs
from train.train_ngafid import FitConfig, _atomic_save, autocast, config_from_constants, lr_factor, write_metrics_once
from utils.runlog import REPO_ROOT, RunLog
from utils.seed import set_seed

RUN_PREFIX = {"fstar": "FstarN", "a0": "A0N"}
NASA_A1, NASA_A2 = 13.0, 10.0


# ---------------------------------------------------------------------------------------------- metrics
def nasa_terms(pred, y):
    d = np.asarray(pred, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    return np.where(d < 0, np.expm1(np.minimum(-d / NASA_A1, 700.0)), np.expm1(np.minimum(d / NASA_A2, 700.0)))


def rul_metrics(pred, y):
    """RMSE, MAE, bias (mean of pred - y), NASA score (sum and mean over segments), n."""
    pred = np.asarray(pred, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if pred.shape != y.shape or pred.ndim != 1:
        raise ValueError("pred and y must be 1-D arrays of the same length")
    if pred.size == 0:
        return {"rmse": float("nan"), "mae": float("nan"), "bias": float("nan"), "nasa_score": float("nan"), "nasa_score_mean": float("nan"), "n": 0}
    e = pred - y
    s = nasa_terms(pred, y)
    return {
        "rmse": float(np.sqrt(np.mean(e * e))), "mae": float(np.mean(np.abs(e))), "bias": float(np.mean(e)),
        "nasa_score": float(s.sum()), "nasa_score_mean": float(s.mean()), "n": int(pred.size),
    }


# ---------------------------------------------------------------------------------------------- G5.4
def check_g54(store):
    """G5.4: the model file has no theta and no X_v channel, and the model input has W (4) and X_s (14) only. Raises AssertionError otherwise."""
    low = {str(n).lower() for n in store.channels}
    bad = sorted(n for n in (*THETA_NAMES, *XV_NAMES) if n.lower() in low)
    if bad:
        raise AssertionError(f"G5.4: the model file has the channels {bad}, which are theta or X_v. They are never model inputs.")
    if len(store.w_names) != N_W or len(store.x_s_names) != N_XS:
        raise AssertionError(f"G5.4: the model file has {len(store.w_names)} W channels and {len(store.x_s_names)} X_s channels, expected {N_W} and {N_XS}")
    return {"channels": [str(c) for c in store.channels], "n_w": len(store.w_names), "n_x_s": len(store.x_s_names), "theta_or_xv_channels": []}


# ---------------------------------------------------------------------------------------------- evaluation
@torch.no_grad()
def evaluate_rul(model, loader, device, cfg):
    """Predictions of a loader. Returns a dict of numpy arrays (pred, y, unit, cycle, fc, hs) and the mean squared error."""
    model.eval()
    cols = {k: [] for k in ("pred", "y", "unit", "cycle", "fc", "hs")}
    for batch in loader:
        inp = ncmapss_inputs(batch, device=device)
        with autocast(device, cfg.precision):
            out = model(inp)
        cols["pred"].append(out["rul"].float().cpu().numpy())
        cols["y"].append(batch["y"].numpy())
        for k in ("unit", "cycle", "fc", "hs"):
            cols[k].append(batch[k].numpy())
    res = {k: np.concatenate(v) for k, v in cols.items()}
    res["loss"] = float(np.mean((res["pred"].astype(np.float64) - res["y"].astype(np.float64)) ** 2))
    return res


# ---------------------------------------------------------------------------------------------- fit
def fit_rul(model, train_ds, val_ds, cfg: FitConfig, run_dir, device=None, resume=True, on_epoch_end=None, log=print):
    """Train. Resumes from run_dir/last.pt. Returns the metrics dict (also written to metrics.json when the run is complete)."""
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

    st = {"epoch": 0, "step": 0, "best_rmse": math.inf, "best_epoch": 0, "bad": 0, "history": [], "best_metrics": None}
    last_pt, best_pt = run_dir / "last.pt", run_dir / "best.pt"
    if resume and last_pt.exists():
        ck = torch.load(last_pt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        st = ck["state"]
        log(f"{run_dir.name}: resumed after epoch {st['epoch']} (step {st['step']}).")

    val_loader = make_loader(val_ds, cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)
    stop = None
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
            inp = ncmapss_inputs(batch, device=device)
            y = batch["y"].to(device)
            with autocast(device, cfg.precision):
                out = model(inp)
            loss = torch.mean((out["rul"].float() - y) ** 2)  # MSE on the raw Y (PLAN P5.9)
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
        ev = evaluate_rul(model, val_loader, device, cfg)
        m = rul_metrics(ev["pred"], ev["y"])
        row["val_loss"] = ev["loss"]
        row.update({f"val_{k}": v for k, v in m.items() if k in ("rmse", "mae", "nasa_score")})
        r = m["rmse"]
        r = math.inf if (r is None or math.isnan(r)) else r
        if r < st["best_rmse"]:
            st.update(best_rmse=r, best_epoch=st["epoch"], bad=0, best_metrics=m)
            _atomic_save(model.state_dict(), best_pt)
            np.savez(run_dir / "val_predictions.npz", **{k: v for k, v in ev.items() if k != "loss"})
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
        "run_dir": run_dir.name, "fit_config": asdict(cfg), "n_params": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "epochs_run": st["epoch"], "steps": st["step"], "best_epoch": st["best_epoch"], "stop_reason": stop,
        "val": st["best_metrics"], "history": st["history"], "run_seconds": seconds, "train_gpu_hours": seconds / 3600.0,
        "peak_gpu_mb": max([r.get("peak_gpu_mb", 0.0) for r in st["history"]] + [peak_mb]),
    }
    write_metrics_once(run_dir, result)
    return result


# ---------------------------------------------------------------------------------------------- final evaluation on the EVAL units (R15)
def _write_json_once(path, obj):
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} exists")
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def final_eval(run_dir, model, store, stats, cfg, device=None, log=print):
    """RMSE and NASA score of the best-VAL checkpoint on the EVAL units. Needs a finished run. Writes eval_metrics.json and eval_predictions.npz once."""
    run_dir = Path(run_dir)
    out_json = run_dir / "eval_metrics.json"
    if out_json.exists():
        log(f"{run_dir.name}: EVAL already evaluated (eval_metrics.json exists). Skipped.")
        return json.loads(out_json.read_text(encoding="utf-8"))
    if not (run_dir / "metrics.json").exists() or not (run_dir / "best.pt").exists():
        raise RuntimeError(f"{run_dir.name}: the EVAL units are for the final evaluation of a finished run (metrics.json and best.pt). R15.")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True))
    model.to(device)
    ds = NcmapssDataset(store, "eval", stats["mean"], stats["std"], eval_ok=True)
    ev = evaluate_rul(model, make_loader(ds, cfg.batch_size, shuffle=False, num_workers=cfg.num_workers), device, cfg)
    dev_fc = sorted({int(f) for split in ("train", "val") for f in store.arrays["fc"][store.indices(split)]})
    seen = np.isin(ev["fc"], dev_fc)
    res = {
        "run_dir": run_dir.name, "checkpoint": "best.pt (best VAL RMSE epoch)", "n_eval_units": len({int(u) for u in ev["unit"]}),
        "eval": rul_metrics(ev["pred"], ev["y"]),
        "by_unit": {str(u): {"fc": int(ev["fc"][ev["unit"] == u][0]), **rul_metrics(ev["pred"][ev["unit"] == u], ev["y"][ev["unit"] == u])} for u in sorted({int(u) for u in ev["unit"]})},
        "dev_fc": dev_fc, "fc_seen_in_dev": rul_metrics(ev["pred"][seen], ev["y"][seen]), "fc_not_seen_in_dev": rul_metrics(ev["pred"][~seen], ev["y"][~seen]),
        "mean_predictor": {"y_mean_train": float(model.y_mean), **rul_metrics(np.full(ev["y"].shape, float(model.y_mean)), ev["y"])},  # a reference: no model, the TRAIN mean of Y
        "nasa_definition": f"d = predicted - true RUL; exp(-d/{NASA_A1:g}) - 1 if d < 0 else exp(d/{NASA_A2:g}) - 1; summed over the EVAL segments",
    }
    np.savez(run_dir / "eval_predictions.npz", **{k: v for k, v in ev.items() if k != "loss"})
    _write_json_once(out_json, res)
    log(f"{run_dir.name}: EVAL rmse={res['eval']['rmse']:.4g} nasa_score={res['eval']['nasa_score']:.4g} n={res['eval']['n']}")
    return res


# ---------------------------------------------------------------------------------------------- command line
def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, choices=list(KINDS), help="fstar = F*-N, a0 = A0-N")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", required=True, type=int)
    ap.add_argument("--lr", type=float, default=None, help="default: the learning rate of the model family (F*: configs/model_fstar.yaml, A0: plan_constants.yaml)")
    ap.add_argument("--max-epochs", type=int, default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--runs-root", default="runs")
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--backend", default="auto", choices=["auto", "fused", "ref"])
    ap.add_argument("--no-eval", action="store_true", help="skip the final EVAL evaluation (smoke tests)")
    ap.add_argument("--limit-train", type=int, default=None, help="smoke tests only")
    ap.add_argument("--limit-val", type=int, default=None, help="smoke tests only")
    return ap


def y_statistics(store, index):
    y = np.asarray(store.arrays["y"], dtype=np.float64)[np.asarray(index)]
    return float(y.mean()), float(max(y.std(), 1e-6))


def main(argv=None, store=None, stats_path=None):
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
    stats = ncmapss_stats(store, stats_path)
    tr = NcmapssDataset(store, "train", stats["mean"], stats["std"])
    va = NcmapssDataset(store, "val", stats["mean"], stats["std"])
    if args.limit_train:
        tr.index = tr.index[: args.limit_train]
    if args.limit_val:
        va.index = va.index[: args.limit_val]

    over = {"num_workers": args.num_workers, "max_steps": args.max_steps}
    if args.max_epochs is not None:
        over["max_epochs"] = args.max_epochs
    lr = args.lr if args.lr is not None else learning_rate(args.model)
    cfg = config_from_constants(args.batch_size, args.seed, lr, **over)
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    y_mean, y_std = y_statistics(store, tr.index)
    set_seed(args.seed)
    model = build_rul_model(args.model, y_mean, y_std, backend=args.backend)
    if not (run_dir / "config.yaml").exists():
        RunLog(run_id, {
            "task": "P5.9-P5.11", "model": KIND_LABEL[args.model], "subset": subset, "seed": args.seed, "fit_config": asdict(cfg),
            "note": "RUL regression, MSE on raw Y (no cap), early stop on VAL RMSE, phase-delta off. FitConfig w_binary and w_issue are not used.",
            "model_config": model.config, "n_params": model.n_params, "n_train": len(tr), "n_val": len(va), "n_eval": int(store.indices("eval").size),
            "y_mean": y_mean, "y_std": y_std, "units": {s: store.units(s) for s in ("train", "val", "eval")}, "g5_4": g54,
            "limits": {"train": args.limit_train, "val": args.limit_val}, "device": str(device),
        }, root=root)
    res = fit_rul(model, tr, va, cfg, run_dir, device=device)
    summary = {k: res[k] for k in ("epochs_run", "best_epoch", "stop_reason", "val", "train_gpu_hours", "peak_gpu_mb")}
    if not args.no_eval:
        ev = final_eval(run_dir, model, store, stats, cfg, device)
        summary["eval"] = ev["eval"]
    print(json.dumps(summary, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
