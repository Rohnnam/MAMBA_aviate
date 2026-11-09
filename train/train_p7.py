"""P7.2, P7.3, P7.5 (DEC-55). Train one P7 variant of F*-N on N-CMAPSS DS02, seed 0.

    python -m train.train_p7 --variant grl --lam 0.1 --batch-size 16     # GRL_l0.1_ds02_s0   (lam from GRL_LAMBDAS)
    python -m train.train_p7 --variant f4  --batch-size 16               # F4_ds02_s0         (lam = F4_LAMBDA)
    python -m train.train_p7 --variant regime --batch-size 16            # REGN_ds02_s0

GRL runs (fit_rul_grl below). The model is the F*-N model; R is the pooled representation of its RUL head. An adversary (audit/erasure.py, 2-layer MLP on R) predicts the
6 W summaries (z-scored with the TRAIN cycles) through a gradient reversal layer with scale lam. Loss = MSE on the raw Y (as F*-N)  +  y_std^2 * MSE of the adversary on the
z-scored summaries. The factor y_std^2 puts the two errors in the same units (a RUL error of one standard deviation weighs as much as an adversary error of one standard
deviation), so lam has the usual meaning of a domain-adversarial lambda. lam is constant (no ramp). One AdamW over the model and the adversary, lr from configs/model_fstar.yaml.
The gradient norm is clipped to 1.0 for the model and, separately, for the adversary. So lam = 0 gives back the F*-N training exactly (tests/test_p7a_train.py checks it).
Everything else is fit_rul of train/train_ncmapss.py, copied line by line (see the comments "P7:" for the changes): AdamW, weight decay 0.01, 5 % warmup, cosine, bf16,
at most 30 epochs, patience 5, early stop on the VAL RMSE of the RUL head, best.pt = the RUL model of the best epoch (the same file format as the F*-N runs), last.pt after each epoch.

Regime run: fit_rul of train/train_ncmapss.py as it is, on models.p7_models.RegimeDataset. The k-means fit is written to runs/<run_id>/regime_normalizer.npz.

R15: the EVAL units are NOT read by these runs. The extraction of P7B reads them once. Files as in P5/P6: config.yaml, commit.txt, env.txt, last.pt, best.pt,
val_predictions.npz, metrics.json (and regime_normalizer.npz for the regime run).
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

from audit import erasure
from data import ncmapss as nc
from data.datasets import NcmapssDataset, make_loader, ncmapss_stats
from models.ncmapss_models import learning_rate, ncmapss_inputs
from models.p7_models import EXPECTED_PARAMS, LABEL, VARIANTS, RegimeDataset, build_p7_model, fit_regime_normalizer, run_id
from train.train_ncmapss import check_g54, fit_rul, rul_metrics, y_statistics
from train.train_ngafid import FitConfig, _atomic_save, autocast, config_from_constants, lr_factor, write_metrics_once
from utils.runlog import REPO_ROOT, RunLog
from utils.seed import set_seed

TASK = {"grl": "P7.2", "f4": "P7.3", "regime": "P7.5"}
WSUM_MANIFEST = "docs/results/P6_inputs.sha256"


# ---------------------------------------------------------------------------------------------- evaluation
@torch.no_grad()
def evaluate_grl(model, adversary, wt, loader, device, cfg):
    """As train.train_ncmapss.evaluate_rul (same autocast, same outputs), and the mean squared error of the adversary on the z-scored W summaries (lam has no meaning here)."""
    model.eval()
    adversary.eval()
    cols = {k: [] for k in ("pred", "y", "unit", "cycle", "fc", "hs")}
    adv_sum, adv_n = 0.0, 0
    for batch in loader:
        inp = ncmapss_inputs(batch, device=device)
        with autocast(device, cfg.precision):
            out = model(inp)
        tgt = torch.from_numpy(wt.rows(batch["unit"].numpy(), batch["cycle"].numpy())).to(device)
        pw = adversary(out["R"].float(), 0.0)
        adv_sum += float(((pw.float() - tgt) ** 2).sum())
        adv_n += int(tgt.numel())
        cols["pred"].append(out["rul"].float().cpu().numpy())
        cols["y"].append(batch["y"].numpy())
        for k in ("unit", "cycle", "fc", "hs"):
            cols[k].append(batch[k].numpy())
    res = {k: np.concatenate(v) for k, v in cols.items()}
    res["loss"] = float(np.mean((res["pred"].astype(np.float64) - res["y"].astype(np.float64)) ** 2))
    res["adv_loss"] = adv_sum / max(1, adv_n)
    return res


# ---------------------------------------------------------------------------------------------- fit (fit_rul with an adversary)
def fit_rul_grl(model, adversary, lam, wt, train_ds, val_ds, cfg: FitConfig, run_dir, device=None, resume=True, log=print):
    """Train with the gradient-reversal adversary. Resumes from run_dir/last.pt. Returns the metrics dict (also written to metrics.json when the run is complete)."""
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    done = run_dir / "metrics.json"
    if done.exists():
        log(f"{run_dir.name}: complete (metrics.json exists). Skipped.")
        return json.loads(done.read_text(encoding="utf-8"))

    model.to(device)
    adversary.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    adv_params = list(adversary.parameters())  # P7: the adversary has its own parameter group and its own gradient clip
    opt = torch.optim.AdamW([{"params": params}, {"params": adv_params}], lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps_per_epoch = math.ceil(len(train_ds) / cfg.batch_size)
    total_steps = cfg.max_epochs * steps_per_epoch
    if cfg.max_steps is not None:
        total_steps = min(total_steps, int(cfg.max_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, total_steps, cfg.warmup_fraction))
    adv_weight = float(model.y_std) ** 2  # P7: the adversary error in the units of the RUL loss

    st = {"epoch": 0, "step": 0, "best_rmse": math.inf, "best_epoch": 0, "bad": 0, "history": [], "best_metrics": None}
    last_pt, best_pt = run_dir / "last.pt", run_dir / "best.pt"
    if resume and last_pt.exists():
        ck = torch.load(last_pt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        adversary.load_state_dict(ck["adversary"])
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
        adversary.train()
        loader = make_loader(train_ds, cfg.batch_size, shuffle=True, seed=cfg.seed * 100003 + epoch, num_workers=cfg.num_workers)
        t0 = time.time()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        sum_loss, sum_adv, sum_gn, nb = 0.0, 0.0, 0.0, 0
        for batch in loader:
            inp = ncmapss_inputs(batch, device=device)
            y = batch["y"].to(device)
            tgt = torch.from_numpy(wt.rows(batch["unit"].numpy(), batch["cycle"].numpy())).to(device)  # P7: the z-scored W summaries of the batch
            with autocast(device, cfg.precision):
                out = model(inp)
            loss_rul = torch.mean((out["rul"].float() - y) ** 2)  # MSE on the raw Y (PLAN P5.9)
            loss_adv = erasure.adversary_loss(adversary(out["R"], lam), tgt)  # P7: R goes through the gradient reversal layer
            loss = loss_rul + adv_weight * loss_adv
            if not torch.isfinite(loss):
                raise FloatingPointError(f"loss is {float(loss.detach())} at step {st['step']} (epoch {epoch}). Stop.")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
            torch.nn.utils.clip_grad_norm_(adv_params, cfg.grad_clip)  # P7
            opt.step()
            sched.step()
            st["step"] += 1
            nb += 1
            sum_loss += float(loss_rul.detach())
            sum_adv += float(loss_adv.detach())
            sum_gn += float(gn)
            if cfg.max_steps is not None and st["step"] >= cfg.max_steps:
                break
        row = {
            "epoch": epoch + 1, "steps": st["step"], "train_loss": sum_loss / max(1, nb), "train_adv_loss": sum_adv / max(1, nb), "grad_norm_mean": sum_gn / max(1, nb),
            "lr_end": opt.param_groups[0]["lr"], "train_seconds": time.time() - t0,
        }
        if device.type == "cuda":
            peak_mb = max(peak_mb, torch.cuda.max_memory_allocated(device) / 2**20)
            row["peak_gpu_mb"] = torch.cuda.max_memory_allocated(device) / 2**20
        st["epoch"] = epoch + 1
        ev = evaluate_grl(model, adversary, wt, val_loader, device, cfg)
        m = rul_metrics(ev["pred"], ev["y"])
        row["val_loss"] = ev["loss"]
        row["val_adv_loss"] = ev["adv_loss"]
        row.update({f"val_{k}": v for k, v in m.items() if k in ("rmse", "mae", "nasa_score")})
        r = m["rmse"]
        r = math.inf if (r is None or math.isnan(r)) else r
        if r < st["best_rmse"]:
            st.update(best_rmse=r, best_epoch=st["epoch"], bad=0, best_metrics=m)
            _atomic_save(model.state_dict(), best_pt)  # the RUL model only: the same file format as the F*-N runs
            np.savez(run_dir / "val_predictions.npz", **{k: v for k, v in ev.items() if k not in ("loss", "adv_loss")})
        else:
            st["bad"] += 1
        row["seconds"] = time.time() - t0  # training and evaluation of this epoch
        st["history"].append(row)
        _atomic_save({"model": model.state_dict(), "adversary": adversary.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "state": st}, last_pt)
        log(f"{run_dir.name}: " + " ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))
    if stop is None:
        stop = "max_epochs" if st["epoch"] >= cfg.max_epochs else "max_steps"
    if cfg.max_steps is not None and st["step"] >= cfg.max_steps and stop == "max_epochs":
        stop = "max_steps"

    seconds = sum(r["seconds"] for r in st["history"])
    best_row = next((r for r in st["history"] if r["epoch"] == st["best_epoch"]), None)
    result = {
        "run_dir": run_dir.name, "fit_config": asdict(cfg), "n_params": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "epochs_run": st["epoch"], "steps": st["step"], "best_epoch": st["best_epoch"], "stop_reason": stop,
        "val": st["best_metrics"], "history": st["history"], "run_seconds": seconds, "train_gpu_hours": seconds / 3600.0,
        "peak_gpu_mb": max([r.get("peak_gpu_mb", 0.0) for r in st["history"]] + [peak_mb]),
        "grl": {"lambda": float(lam), "adversary_params": int(sum(p.numel() for p in adversary.parameters())),
                "val_adv_loss_at_best_epoch": None if best_row is None else best_row["val_adv_loss"]},
    }
    write_metrics_once(run_dir, result)
    return result


# ---------------------------------------------------------------------------------------------- command line
def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--variant", required=True, choices=list(VARIANTS), help="grl = F*-N + GRL (needs --lam), f4 = GRL with lam = F4_LAMBDA, regime = regime normalization")
    ap.add_argument("--lam", type=float, default=None, help="gradient reversal scale, one of GRL_LAMBDAS (variant grl)")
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


def main(argv=None, store=None, stats_path=None, stats=None, wsum=None):
    args = build_parser().parse_args(argv)
    consts = erasure.constants()
    if args.variant == "grl":
        if args.lam is None or not any(math.isclose(args.lam, v, rel_tol=1e-9) for v in consts["GRL_LAMBDAS"]):
            print(f"STOP: --lam must be one of GRL_LAMBDAS {consts['GRL_LAMBDAS']} for the variant grl, got {args.lam}.")
            return 1
        lam = float(args.lam)
    elif args.variant == "f4":
        if args.lam is not None and not math.isclose(args.lam, consts["F4_LAMBDA"], rel_tol=1e-9):
            print(f"STOP: the variant f4 uses lam = F4_LAMBDA = {consts['F4_LAMBDA']:g}, not {args.lam}.")
            return 1
        lam = float(consts["F4_LAMBDA"])
    else:
        lam = None
        if args.lam is not None:
            print("STOP: the regime variant has no --lam.")
            return 1

    store = store or nc.NcmapssStore()
    subset = str(store.splits["subset"]).lower()
    rid = args.run_id or run_id(args.variant, lam, subset, args.seed)
    root = Path(args.runs_root)
    root = root if root.is_absolute() else REPO_ROOT / root
    run_dir = root / rid
    if run_dir.exists() and not (run_dir / "config.yaml").exists():
        print(f"STOP: {run_dir} exists but has no config.yaml. I do not delete it. Remove it by hand or use another --run-id.")
        return 1

    g54 = check_g54(store)
    stats = stats or ncmapss_stats(store, stats_path)
    over = {"num_workers": args.num_workers, "max_steps": args.max_steps}
    if args.max_epochs is not None:
        over["max_epochs"] = args.max_epochs
    cfg = config_from_constants(args.batch_size, args.seed, learning_rate("fstar"), **over)
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))

    normalizer = None
    if args.variant == "regime":
        norm_path = run_dir / "regime_normalizer.npz"
        normalizer = erasure.RegimeNormalizer.load(norm_path) if norm_path.exists() else fit_regime_normalizer(store, stats, consts["REGIME_KMEANS"], seed=0)
        tr = RegimeDataset(store, "train", stats["mean"], stats["std"], normalizer)
        va = RegimeDataset(store, "val", stats["mean"], stats["std"], normalizer)
    else:
        tr = NcmapssDataset(store, "train", stats["mean"], stats["std"])
        va = NcmapssDataset(store, "val", stats["mean"], stats["std"])
    if args.limit_train:
        tr.index = tr.index[: args.limit_train]
    if args.limit_val:
        va.index = va.index[: args.limit_val]
    y_mean, y_std = y_statistics(store, tr.index)
    set_seed(args.seed)
    model = build_p7_model(args.variant, y_mean, y_std, backend=args.backend)
    if model.n_params != EXPECTED_PARAMS:
        print(f"STOP: the model has {model.n_params} parameters. DEC-55 expects {EXPECTED_PARAMS} (F*-N).")
        return 1

    adversary = wt = None
    grl_cfg = {}
    if lam is not None:
        w = wsum or erasure.load_wsummaries(store, manifest=(REPO_ROOT / WSUM_MANIFEST if (REPO_ROOT / WSUM_MANIFEST).is_file() else None))
        wt = erasure.WTargets(store, w["wsum"], tr.index)
        adversary = erasure.Adversary(model.d_model, erasure.N_W_SUMMARIES)  # built after the model: the model's initial weights are those of the F*-N run of the same seed
        grl_cfg = {
            "lambda": lam, "lambda_schedule": "constant", "adversary": {"layers": "Linear(64,64) ReLU Linear(64,6)", "params": adversary.n_params},
            "targets": list(erasure.W_SUMMARIES), "target_mean_train": wt.mean.tolist(), "target_std_train": wt.std.tolist(), "target_fit_units": wt.fit_units,
            "loss": "MSE_raw(RUL) + y_std^2 * MSE(adversary, z-scored W summaries)", "adv_weight": float(y_std) ** 2, "clip": "model and adversary separately, 1.0 each",
            "wsum_file": w["file"], "wsum_sha256": w["sha256"], "fc_target": "none (the dev units have one flight class, DEC-55 a)",
        }
    if not (run_dir / "config.yaml").exists():
        RunLog(rid, {
            "task": TASK[args.variant], "decision": "DEC-55", "model": LABEL[args.variant], "subset": subset, "seed": args.seed, "fit_config": asdict(cfg),
            "note": "RUL regression as F*-N (DEC-47). The EVAL units are not read by this run (R15).", "grl": grl_cfg,
            "regime": None if normalizer is None else {"k": normalizer.k, "counts": normalizer.counts.tolist(), "inertia": normalizer.inertia, "fit_units": store.units("train") + store.units("val")},
            "model_config": model.config, "n_params": model.n_params, "n_train": len(tr), "n_val": len(va), "n_eval": int(store.indices("eval").size),
            "y_mean": y_mean, "y_std": y_std, "units": {s: store.units(s) for s in ("train", "val", "eval")}, "g5_4": g54,
            "limits": {"train": args.limit_train, "val": args.limit_val}, "device": str(device),
        }, root=root)
    if normalizer is not None and not (run_dir / "regime_normalizer.npz").exists():
        normalizer.save(run_dir / "regime_normalizer.npz")

    if adversary is not None:
        res = fit_rul_grl(model, adversary, lam, wt, tr, va, cfg, run_dir, device=device)
    else:
        res = fit_rul(model, tr, va, cfg, run_dir, device=device)
    summary = {k: res[k] for k in ("epochs_run", "best_epoch", "stop_reason", "val", "train_gpu_hours", "peak_gpu_mb", "n_params")}
    if "grl" in res:
        summary["grl"] = res["grl"]
    print(json.dumps(summary, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
