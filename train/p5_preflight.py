"""P5 preflight (PLAN 5.7 and P3.7 applied to the P4 models, before any P5 run). A measurement. It trains nothing that is kept.

    python -m train.p5_preflight          # writes docs/results/P5_preflight.json
    python -m train.p5_preflight --models A3x_d64_w64_m1 A3x_d64_w256_m1   # measures only these models, adds them to docs/results/P5_preflight_extra.json

For each model of CONFIGS, on the DEV fold 0 data and the GPU:
  1. batch size: the rule of P3.7 (DEC-26). The largest of BATCH_SIZE_CANDIDATES (32, 16, 8, 4) that trains 3 steps without out-of-memory on B copies of the
     longest DEV flight (the worst case of a padded batch), bf16 autocast.
  2. time: TIMING_STEPS real training steps at that batch size on real DEV fold 0 TRAIN flights (shuffled, seed 0), bf16 autocast, the first WARMUP steps not counted.
     Then VAL_BATCHES forward-only batches on VAL flights. From these: seconds per epoch = steps per epoch x seconds per step + validation batches x seconds per batch.
  3. hours per run = seconds per epoch x epochs / 3600. Epochs: the mean epochs of the four A0 DEV runs of P3 (read from runs/A0_dev*_s0/metrics.json), and the cap, 30.
The projection (PLAN 5.7): the runs of Section 8 (NGAFID, P5 to P10), with the measured hours. "conservative" uses the slowest measured F model for every F run
(F = A3x, the models with all components). "expected" uses A3x_d64_w128_m1. Plus the P3 hours already used and 10 GPU hours for N-CMAPSS.
It decides nothing. The decision about the budget is a decision record made from this file.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path

import torch

from utils.runlog import REPO_ROOT

CONFIGS = ["A0", "A1x_d64_m1", "A2x_d64_w128_m1", "A3x_d64_w128_m1", "A3x_d128_w128_m1", "A3x_d64_w512_m1", "A3x_d128_w512_m1",
           "A3x_d64_w128_m2", "A3x_d128_w128_m2"]
TIMING_STEPS = 40
WARMUP = 5
VAL_BATCHES = 8
CAP_EPOCHS = 30
P3_HOURS = 14.44  # PLAN 5.7 and DEC-30: the 16 runs of P3
NCMAPSS_HOURS = 10.0
F_RUNS = {"P5.1": 4, "P5.2": 3, "P5.4": 12, "P5.6": 4, "P5.7": 8, "P5.8": 4, "P8": 15, "P10": 6}  # runs with a model of F type, up to
M2_RUNS = {"P5.3": 1}
A0_RUNS = {"P5.7": 8}  # A0 seeds 1 and 2 on four folds
OUT = "docs/results/P5_preflight.json"
EXTRA_OUT = "docs/results/P5_preflight_extra.json"  # models measured after the first preflight (stage 2 needs W = 64 and 256). OUT is never rewritten by --models.


def mean_a0_epochs(root=None):
    """Mean epochs_run of the A0 DEV runs of P3, or None if the files are not there."""
    root = Path(root or REPO_ROOT / "runs")
    vals = []
    for f in range(4):
        p = root / f"A0_dev{f}_s0" / "metrics.json"
        if p.is_file():
            vals.append(float(json.loads(p.read_text(encoding="utf-8"))["epochs_run"]))
    return sum(vals) / len(vals) if len(vals) == 4 else None


def epoch_seconds(sec_per_step, n_train, batch_size, sec_per_val_batch, n_val):
    return math.ceil(n_train / batch_size) * sec_per_step + math.ceil(n_val / batch_size) * sec_per_val_batch


def project(hours_f_max, hours_f_base, hours_m2, hours_a0, p3_hours=P3_HOURS, ncmapss=NCMAPSS_HOURS):
    """Hours per run in, projected GPU hours out. The six numbers are hours of one run."""
    nf, nm, na = sum(F_RUNS.values()), sum(M2_RUNS.values()), sum(A0_RUNS.values())
    cons = nf * hours_f_max + nm * hours_m2 + na * hours_a0
    expc = nf * hours_f_base + nm * hours_m2 + na * hours_a0
    return {"runs": {"F": nf, "mamba2": nm, "A0": na}, "conservative_p5_to_p10_hours": cons, "expected_p5_to_p10_hours": expc,
            "conservative_total": cons + p3_hours + ncmapss, "expected_total": expc + p3_hours + ncmapss, "p3_hours": p3_hours, "ncmapss_hours": ncmapss}


def time_train(model, loader, groups, device, steps=TIMING_STEPS, warmup=WARMUP, lr=1e-3):
    """Seconds per real training step (bf16 autocast, clip, AdamW), and peak GPU MB. The model is left in a changed state: use a fresh model afterwards."""
    from train import inputs as tin
    from train import losses as tl
    from train import train_ngafid as tt

    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    times, n = [], 0
    for batch in loader:
        t0 = time.time()
        inp = tin.make_inputs(batch, groups, device)
        yb, yc = tin.make_targets(batch, device)
        with tt.autocast(device, "bf16"):
            out = model(inp)
        loss, _ = tl.fleet_loss(out, yb, yc)
        if not torch.isfinite(loss):
            raise FloatingPointError("loss is not finite")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        times.append(time.time() - t0)
        n += 1
        if n >= steps + warmup:
            break
    use = times[warmup:] or times
    peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None
    return sum(use) / len(use), peak, len(use)


def time_eval(model, loader, groups, device, batches=VAL_BATCHES):
    from train import inputs as tin
    from train import train_ngafid as tt

    model.eval()
    times = []
    with torch.no_grad():
        for i, batch in enumerate(loader):
            t0 = time.time()
            inp = tin.make_inputs(batch, groups, device)
            with tt.autocast(device, "bf16"):
                model(inp)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            times.append(time.time() - t0)
            if i + 1 >= batches:
                break
    use = times[1:] or times
    return sum(use) / len(use)


def run(out=OUT, device="auto", configs=None, log=print):
    import models.grid  # noqa: F401
    from data import ngafid as ng
    from data.datasets import alldev_dataset, channel_groups, collate_ngafid, fold_datasets, make_loader
    from models.registry import build_model, load_constants
    from train import batch_size_search as bs
    from utils.seed import set_seed

    c = load_constants()
    cands = [int(b) for b in c["training"]["BATCH_SIZE_CANDIDATES"]]
    dev = torch.device("cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device))
    store = ng.NgafidStore()
    groups = channel_groups(store)
    bs.GROUPS_HOLDER["groups"] = groups
    sizes = {g: len(ix) for g, ix in groups.items()}
    mi, header_len = bs.longest_dev_flight(store)
    item = alldev_dataset(store, [mi]).item(mi)
    tr, va = fold_datasets(store, "dev", 0)
    n_train, n_val = len(tr), len(va)
    epochs_a0 = mean_a0_epochs()
    res = {"task": "P5 preflight (PLAN 5.7)", "device": str(dev), "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else None,
           "candidates": cands, "longest_dev_flight": {"master_index": mi, "length": int(item["x"].shape[0])}, "n_train_fold0": n_train, "n_val_fold0": n_val,
           "timing_steps": TIMING_STEPS, "warmup_steps": WARMUP, "val_batches": VAL_BATCHES, "epochs_a0_mean": epochs_a0, "epochs_cap": CAP_EPOCHS, "models": {}}
    for name in (configs or CONFIGS):
        log(f"{name}: batch size search")
        model_fn = lambda n=name: build_model(n, sizes, backend="auto")  # noqa: E731

        def attempt(b, model_fn=model_fn):
            t = bs.try_batch_size(model_fn, collate_ngafid([item] * b), groups, dev, steps=3)
            log(f"  batch size {b}: {'ok' if t['ok'] else t['error']}" + (f", peak {t['peak_alloc_mb']:.0f} MB" if t["peak_alloc_mb"] is not None else ""))
            return t

        chosen, trials = bs.search(cands, attempt)
        row = {"batch_size": chosen, "trials": trials}
        if chosen is not None:
            set_seed(0)
            m = model_fn().to(dev)
            row["n_params"] = int(sum(p.numel() for p in m.parameters()))
            sps, peak, n = time_train(m, make_loader(tr, chosen, shuffle=True, seed=0), groups, dev)
            row.update(seconds_per_step=sps, peak_train_mb=peak, timed_steps=n)
            m = model_fn().to(dev)
            spv = time_eval(m, make_loader(va, chosen, shuffle=False), groups, dev)
            ep = epoch_seconds(sps, n_train, chosen, spv, n_val)
            row.update(seconds_per_val_batch=spv, seconds_per_epoch=ep, hours_per_run_at_cap=ep * CAP_EPOCHS / 3600.0)
            if epochs_a0 is not None:
                row["hours_per_run_at_a0_epochs"] = ep * epochs_a0 / 3600.0
            del m
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            log(f"  -> batch {chosen}, {sps:.3f} s/step, {ep:.0f} s/epoch, {row['hours_per_run_at_cap']:.2f} h per run at the cap")
        res["models"][name] = row
    ok = all(r["batch_size"] is not None for r in res["models"].values())
    res["complete"] = bool(ok)
    key = "hours_per_run_at_a0_epochs" if epochs_a0 is not None else "hours_per_run_at_cap"
    done = {n: r for n, r in res["models"].items() if r["batch_size"] is not None}
    f_names = [n for n in done if n.startswith("A3x_") and n.endswith("_m1")]
    m2_names = [n for n in done if n.endswith("_m2")]
    if "A0" in done and f_names and m2_names and "A3x_d64_w128_m1" in done:
        for tag, k in (("at_a0_epochs", key), ("at_cap", "hours_per_run_at_cap")):
            if k not in done["A0"]:
                continue
            res[f"projection_{tag}"] = project(max(done[n][k] for n in f_names), done["A3x_d64_w128_m1"][k], max(done[n][k] for n in m2_names), done["A0"][k])
    path = Path(out)
    path = path if path.is_absolute() else REPO_ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    log(f"written: {path}")
    return res


def merge_models(path, prior):
    """Put the models of an earlier extra file (prior: dict name -> row) back into the file just written, unless the new file has the model."""
    path = Path(path)
    res = json.loads(path.read_text(encoding="utf-8"))
    for n, row in prior.items():
        res["models"].setdefault(n, row)
    res["complete"] = all(r.get("batch_size") is not None for r in res["models"].values())
    path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--models", nargs="+", default=None, help="measure only these grid models; the result goes to the extra file")
    a = ap.parse_args(argv)
    if a.models:
        import models.grid as grid

        for m in a.models:
            grid.parse_name(m)  # raises ValueError for a name that is not of the grid
        out = a.out or EXTRA_OUT
        if Path(out).name == Path(OUT).name:
            raise SystemExit(f"STOP: --models never writes {OUT}. That file is the first preflight (DEC-38). Use the default {EXTRA_OUT}.")
        p = Path(out) if Path(out).is_absolute() else REPO_ROOT / out
        prior = json.loads(p.read_text(encoding="utf-8")).get("models", {}) if p.is_file() else {}
        r = run(out, a.device, configs=a.models)
        r = merge_models(p, prior)
    else:
        r = run(a.out or OUT, a.device)
    for n, row in r["models"].items():
        print(f"{n:<20} batch {row['batch_size']}  " + (f"{row['seconds_per_epoch']:.0f} s/epoch  {row['hours_per_run_at_cap']:.2f} h/run at cap  peak {row['peak_train_mb']:.0f} MB" if row["batch_size"] else "does not fit"))
    for k in ("projection_at_a0_epochs", "projection_at_cap"):
        if k in r:
            p_ = r[k]
            print(f"{k}: conservative {p_['conservative_total']:.1f} h, expected {p_['expected_total']:.1f} h (budget 150)")
    return 0 if r["complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
