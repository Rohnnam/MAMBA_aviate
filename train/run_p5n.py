"""P5.11. The six N-CMAPSS runs, one after another: F*-N and A0-N, seeds 0, 1, 2 (SEEDS_FINAL). Resumable.

    python -m train.run_p5n --preflight           # measure memory and time first (about a minute), writes docs/results/P5N_preflight.json
    python -m train.run_p5n                       # run what is not complete
    python -m train.run_p5n --status              # show the runs
    python -m train.run_p5n --dry-run             # print the commands

Order: seed 0 (F*-N, A0-N), seed 1 (F*-N, A0-N), seed 2 (F*-N, A0-N). Each run is a call of `python -m train.train_ncmapss` with the run id <FstarN|A0N>_ds02_s<seed>
and the batch size of the preflight file. A run is complete when metrics.json AND eval_metrics.json exist. A run that stopped half way resumes at its last finished epoch.
If metrics.json exists but eval_metrics.json does not, the call does only the final EVAL evaluation. The log of each run: runs/_logs/<run id>.log.
The launcher stops at the first run that fails. It deletes nothing.

The preflight (as P3.7 and DEC-26 do for NGAFID): for each model, the largest batch size of 16, 8, 4 that trains 3 steps without out-of-memory on a batch of the longest TRAIN segments
(the worst case of a padded batch) and stays below 90 % of the GPU memory. 16 is the batch size of F* (DEC-46); the plan sets no N-CMAPSS value. Then TIMING_STEPS real training steps
(shuffled TRAIN segments, bf16 autocast) and one pass over the VAL segments give the seconds per epoch. The EVAL units are not read.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from data import ncmapss as nc
from data.datasets import NcmapssDataset, collate_ncmapss, make_loader, ncmapss_stats
from models.ncmapss_models import KINDS, KIND_LABEL, build_rul_model, learning_rate, ncmapss_inputs
from train import train_ncmapss as tn
from train.train_ngafid import autocast, config_from_constants
from utils.runlog import REPO_ROOT
from utils.seed import set_seed

SEEDS = (0, 1, 2)
PREFLIGHT = "docs/results/P5N_preflight.json"
CANDIDATES = (16, 8, 4)
MEM_FRACTION = 0.9
WORST_STEPS = 3
TIMING_STEPS = 8
WARMUP = 2


def run_id(kind, seed, subset="ds02"):
    return f"{tn.RUN_PREFIX[kind]}_{subset}_s{int(seed)}"


def run_list():
    """Seed-major: after two runs there is one F*-N and one A0-N result."""
    return [dict(kind=k, seed=s) for s in SEEDS for k in KINDS]


def batch_size_for(kind, root=None):
    f = Path(root or REPO_ROOT) / PREFLIGHT
    if not f.is_file():
        raise FileNotFoundError(f"{f} is missing. Run the preflight first:  python -m train.run_p5n --preflight")
    row = json.loads(f.read_text(encoding="utf-8"))["models"].get(kind)
    if not row or not isinstance(row.get("batch_size"), int):
        raise KeyError(f"no batch size for {kind!r} in {f}: the preflight found no batch size that fits. Paste {f} back.")
    return row["batch_size"]


def run_state(root, rid):
    d = Path(root) / rid
    if (d / "metrics.json").exists() and (d / "eval_metrics.json").exists():
        return "complete"
    if (d / "metrics.json").exists():
        return "eval pending"
    if (d / "config.yaml").exists():
        return "partial"
    return "todo"


def print_status(root, runs, out=print):
    done = 0
    for r in runs:
        rid = run_id(r["kind"], r["seed"])
        st = run_state(root, rid)
        extra = ""
        d = Path(root) / rid
        if (d / "metrics.json").exists():
            mj = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
            extra = f"  VAL RMSE {(mj.get('val') or {}).get('rmse'):.3f}  epochs {mj.get('epochs_run')}  {mj.get('train_gpu_hours'):.2f} h  ({mj.get('stop_reason')})"
        if st == "complete":
            done += 1
            ej = json.loads((d / "eval_metrics.json").read_text(encoding="utf-8"))["eval"]
            extra += f"  EVAL RMSE {ej['rmse']:.3f}  NASA {ej['nasa_score']:.4g}"
        out(f"{rid:<18} {st:<13}{extra}")
    out(f"{done} of {len(runs)} complete.")
    return done


def command(r, root, python=None, workers=0, repo_root=None):
    rid = run_id(r["kind"], r["seed"])
    cmd = [python or sys.executable, "-m", "train.train_ncmapss", "--model", r["kind"], "--seed", str(r["seed"]), "--batch-size", str(batch_size_for(r["kind"], repo_root)),
           "--run-id", rid, "--runs-root", str(root)]
    if int(workers) > 0:
        cmd += ["--num-workers", str(int(workers))]
    return cmd


# ---------------------------------------------------------------------------------------------- preflight
def _train_step(model, opt, params, batch, cfg, device):
    inp = ncmapss_inputs(batch, device=device)
    y = batch["y"].to(device)
    with autocast(device, cfg.precision):
        out = model(inp)
    loss = torch.mean((out["rul"].float() - y) ** 2)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
    opt.step()
    return float(loss.detach())


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def measure(kind, bs, store, stats, device, backend="auto"):
    """Memory and time of one model at one batch size. Raises torch.cuda.OutOfMemoryError if the worst-case batch does not fit."""
    tr = NcmapssDataset(store, "train", stats["mean"], stats["std"])
    va = NcmapssDataset(store, "val", stats["mean"], stats["std"])
    y_mean, y_std = tn.y_statistics(store, tr.index)
    set_seed(0)
    model = build_rul_model(kind, y_mean, y_std, backend=backend).to(device)
    cfg = config_from_constants(bs, 0, learning_rate(kind))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    lens = np.diff(store.offsets)[tr.index]
    longest = np.argsort(-lens, kind="stable")[: min(bs, len(tr))]
    worst = collate_ncmapss([tr[int(p)] for p in longest])
    model.train()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for _ in range(WORST_STEPS):
        _train_step(model, opt, params, worst, cfg, device)
    _sync(device)
    peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None
    total = torch.cuda.get_device_properties(device).total_memory / 2**20 if device.type == "cuda" else None
    if peak is not None and peak > MEM_FRACTION * total:
        raise torch.cuda.OutOfMemoryError(f"peak {peak:.0f} MB is above {MEM_FRACTION:.0%} of {total:.0f} MB")
    # typical time: real shuffled batches
    ends = []
    for i, batch in enumerate(make_loader(tr, bs, shuffle=True, seed=0)):
        _train_step(model, opt, params, batch, cfg, device)
        _sync(device)
        ends.append(time.perf_counter())
        if i + 1 >= WARMUP + TIMING_STEPS:
            break
    per_step = float(np.mean(np.diff(ends[WARMUP - 1:]))) if len(ends) > WARMUP else float("nan")
    t0 = time.perf_counter()
    tn.evaluate_rul(model, make_loader(va, bs, shuffle=False), device, cfg)
    _sync(device)
    val_s = time.perf_counter() - t0
    steps = math.ceil(len(tr) / bs)
    epoch_s = steps * per_step + val_s
    return {
        "batch_size": int(bs), "n_params": int(model.n_params), "peak_mb_worst_case_batch": peak, "gpu_total_mb": total, "seconds_per_step": per_step,
        "val_seconds": val_s, "steps_per_epoch": steps, "epoch_seconds": epoch_s, "hours_per_run_30_epochs": epoch_s * 30 / 3600.0,
        "longest_batch_steps": int(lens[longest].max()), "backend": model.backbone.config.get("backend"),
    }


def preflight(root=None, out_path=None, device=None, backend="auto", store=None, stats_path=None, log=print):
    root = Path(root or REPO_ROOT)
    out = Path(out_path or root / PREFLIGHT)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    store = store or nc.NcmapssStore()
    stats = ncmapss_stats(store, stats_path)
    models = {}
    for kind in KINDS:
        row = None
        for bs in CANDIDATES:
            try:
                row = measure(kind, bs, store, stats, device, backend)
                break
            except torch.cuda.OutOfMemoryError as e:
                log(f"{KIND_LABEL[kind]}: batch size {bs} does not fit ({str(e).splitlines()[0][:90]}).")
            finally:
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
        models[kind] = row or {"batch_size": None, "error": "out of memory at every candidate"}
        if row:
            log(f"{KIND_LABEL[kind]}: batch size {row['batch_size']}, peak {row['peak_mb_worst_case_batch'] or 0:.0f} MB of {row['gpu_total_mb'] or 0:.0f} MB (worst-case batch), "
                f"{row['seconds_per_step']:.2f} s/step, {row['epoch_seconds']:.0f} s/epoch, up to {row['hours_per_run_30_epochs']:.2f} h for 30 epochs")
    ok = all(isinstance(m.get("batch_size"), int) for m in models.values())
    tr = store.indices("train")
    lens = np.diff(store.offsets)[tr]
    doc = {
        "schema": "p5n_preflight/1", "task": "P5.11", "date": time.strftime("%Y-%m-%d %H:%M:%S"), "device": str(device),
        "n_train": int(tr.size), "n_val": int(store.indices("val").size), "train_steps_per_segment": {"min": int(lens.min()), "mean": float(lens.mean()), "max": int(lens.max())},
        "models": models,
        "six_runs_hours_upper_bound_30_epochs": (3 * sum(m["hours_per_run_30_epochs"] for m in models.values())) if ok else None,
        "note": "upper bound: 30 epochs for every run; an early stop makes a run shorter. EVAL units were not read.",
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    tmp.replace(out)
    if ok:
        log(f"Six runs, upper bound (30 epochs each): {doc['six_runs_hours_upper_bound_30_epochs']:.2f} h. Written: {out}")
    return doc


# ---------------------------------------------------------------------------------------------- launcher
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--redo", action="store_true", help="with --preflight: measure again and overwrite the file")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--runs-root", default="runs")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--backend", default="auto", choices=["auto", "fused", "ref"])
    a = ap.parse_args(argv)
    root = Path(a.runs_root)
    root = root if root.is_absolute() else REPO_ROOT / root
    runs = run_list()
    if a.preflight:
        if (REPO_ROOT / PREFLIGHT).exists() and not a.redo:
            print(f"{PREFLIGHT} exists. Use --redo to measure again.")
            return 0
        doc = preflight(backend=a.backend)
        return 0 if all(isinstance(m.get("batch_size"), int) for m in doc["models"].values()) else 1
    if a.status:
        print_status(root, runs)
        return 0
    try:
        for r in runs:
            if run_state(root, run_id(r["kind"], r["seed"])) != "complete":
                batch_size_for(r["kind"])
    except (FileNotFoundError, KeyError) as e:
        print(f"STOP: {e}", flush=True)
        return 2
    logs = root / "_logs"
    logs.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    for r in runs:
        rid = run_id(r["kind"], r["seed"])
        if run_state(root, rid) == "complete":
            print(f"{rid}: complete. Skipped.", flush=True)
            continue
        cmd = command(r, root, workers=a.num_workers)
        if a.dry_run:
            print(" ".join(cmd))
            continue
        print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {rid}: start ({run_state(root, rid)})", flush=True)
        t0 = time.time()
        with open(logs / f"{rid}.log", "a", encoding="utf-8") as lf:
            lf.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} start {' '.join(cmd)}\n")
            lf.flush()
            code = subprocess.run(cmd, cwd=REPO_ROOT, stdout=lf, stderr=subprocess.STDOUT).returncode
        if code != 0:
            print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {rid}: FAILED with code {code}. See {logs / (rid + '.log')}. Stopped.", flush=True)
            return 1
        print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {rid}: done in {(time.time() - t0) / 3600:.2f} h", flush=True)
    if not a.dry_run:
        print_status(root, runs, out=lambda s: print(s, flush=True))
        print(f"N-CMAPSS runs done. {(time.time() - t_all) / 3600:.2f} h this session.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
