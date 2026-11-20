"""P10.1. The two final fits on all DEV flights: F* and A0, seed 0 (PLAN P10.1 with AMD-3; PLAN P10.2; DEC-74).

    python -m train.train_p10 --model all       F*, then A0. Resumable: run the same command again after a stop.
    python -m train.train_p10 --model Fstar     one model (or A0)
    python -m train.train_p10 --smoke           64 flights, 1 epoch, both models, in a new folder runs/_smoke_p10_<time>/. Checks the plumbing. It makes no model.
    python -m train.train_p10 --status          show the two runs

What is trained (DEC-74): the locked `train.train_ngafid.fit`, with no validation set (val_ds None: no evaluation, no early stop, no best.pt, no metrics.json), for exactly
the epoch count of docs/results/P10_epochs.json (P10.2). The data are all DEV flights with the statistics of data/stats/ngafid_alldev.json (data.datasets.alldev_dataset).
The HOLDOUT is not opened (R14). F*: model, learning rate and batch size of configs/model_fstar.yaml. A0: the A0 learning rate of plan_constants.yaml and the batch size of P3.7.
Everything else (AdamW, weight decay, warm-up, cosine over the epoch count, grad clip, bf16 autocast, loss weights, seed 0) is what config_from_constants gives, as in the fold runs.

Run directory runs/P10_<Fstar|A0>_alldev_s0/: config.yaml, commit.txt, env.txt (RunLog), last.pt (after each epoch), and at the end final.pt (the weights only) and final.json
(written once; its existence says that the run is complete). A stopped run resumes at its last finished epoch. The order of the flights in epoch e depends only on (seed, e).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path

import torch
import yaml

from utils.runlog import REPO_ROOT, RunLog
from utils.seed import set_seed

KEYS = ("Fstar", "A0")
SEED = 0
EPOCHS_FILE = "docs/results/P10_epochs.json"
EPOCHS_SCHEMA = "p10_epochs/1"
FINAL_SCHEMA = "p10_final/1"
RUN_ID = "P10_{key}_alldev_s0"
SMOKE_FLIGHTS = 64
RELOAD_FLIGHTS = 4
RELOAD_TOL = 1.0e-6  # relative error of R between the trained model and a fresh model loaded from final.pt (a check of the save and load; not a PLAN gate)


class Stop(Exception):
    """A condition that stops the run. main() prints it as STOP and returns 1."""


# ---------------------------------------------------------------------------------------------- small helpers
def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def _count_from(best_epochs):
    """The epoch count of DEV-fold best epochs: the usual median, rounded half up. The same rule as scripts/p10_epochs.py (a test compares the two)."""
    v = sorted(int(x) for x in best_epochs)
    n = len(v)
    med = Fraction(v[n // 2]) if n % 2 else Fraction(v[n // 2 - 1] + v[n // 2], 2)
    return int(math.floor(med + Fraction(1, 2)))


def rel_err(a, b):
    """max|a-b| / (max|b| + 1e-8): the relative error of PLAN section 4 (TOL_REL_EQUIV)."""
    a, b = a.detach().double().cpu(), b.detach().double().cpu()
    return float((a - b).abs().max() / (b.abs().max() + 1e-8))


def write_json_once(path, obj):
    """Write a JSON file that must not exist. Atomic: a temporary file, then a rename (the rename replaces nothing, because the file is checked first)."""
    path = Path(path)
    if path.exists():
        raise Stop(f"{path} exists. It is written once.")
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def save_atomic(obj, path):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------------------------- what to train
def final_specs(root=None):
    """{key: spec}. F*: model, learning rate and batch size of configs/model_fstar.yaml. A0: lr None (the A0 learning rate of plan_constants.yaml) and the P3.7 batch size."""
    root = Path(root or REPO_ROOT)
    from train.batch_sizes import batch_size_for

    f = root / "configs" / "model_fstar.yaml"
    if not f.is_file():
        raise Stop(f"{f} is missing.")
    fs = yaml.safe_load(f.read_text(encoding="utf-8"))
    return {
        "Fstar": {"key": "Fstar", "model": fs["model"], "lr": float(fs["lr"]), "batch_size": int(fs["batch_size"])},
        "A0": {"key": "A0", "model": "A0", "lr": None, "batch_size": int(batch_size_for("A0", root))},
    }


def epochs_from_file(root=None):
    """The epoch count of docs/results/P10_epochs.json. The file must have the schema, four best epochs, and a count that the rule gives from them."""
    f = Path(root or REPO_ROOT) / EPOCHS_FILE
    if not f.is_file():
        raise Stop(f"{f} is missing. It is made by: python scripts/p10_epochs.py --write")
    d = json.loads(f.read_text(encoding="utf-8"))
    if d.get("schema") != EPOCHS_SCHEMA:
        raise Stop(f"{f}: schema is {d.get('schema')!r}, expected {EPOCHS_SCHEMA!r}.")
    be, n = d.get("best_epochs"), d.get("epochs")
    if not isinstance(be, list) or len(be) != 4 or any(isinstance(x, bool) or not isinstance(x, int) or x < 1 for x in be):
        raise Stop(f"{f}: best_epochs must be a list of four whole numbers of 1 or more, not {be!r}.")
    if isinstance(n, bool) or not isinstance(n, int) or n < 1 or n != _count_from(be):
        raise Stop(f"{f}: epochs is {n!r}; the rule gives {_count_from(be)} from {be}.")
    return n


def default_build(name, sizes, backend="auto"):
    import models.grid  # noqa: F401  registers the grid names, as train/train_p5.py does (DEC-37)
    from models.registry import build_model

    return build_model(name, sizes, backend=backend)


def _inputs_of(ds, groups, device, n):
    from data.datasets import collate_ngafid
    from train import inputs as tin

    return tin.make_inputs(collate_ngafid([ds[i] for i in range(min(n, len(ds)))]), groups, device)


def reload_check(name, model, build, sizes, backend, final_pt, ds, groups, device):
    """A fresh model loaded from final.pt must give the same R as the trained model on a few flights (fp32, eval). Returns the relative error."""
    fresh = build(name, sizes, backend)
    fresh.load_state_dict(torch.load(final_pt, map_location="cpu", weights_only=True))
    fresh.to(device).eval()
    model.eval()
    inp = _inputs_of(ds, groups, device, RELOAD_FLIGHTS)
    with torch.no_grad():
        a, b = model(inp)["R"], fresh(inp)["R"]
    return rel_err(a, b)


# ---------------------------------------------------------------------------------------------- one fit
def train_one(key, *, root, runs_root, store, epochs, smoke=False, stats_dir=None, build=None, backend="auto", device=None, num_workers=0, log=print):
    """One final fit. Returns the dict of final.json. Stops (Stop) before any training if the data or the run folder are not as expected."""
    from data.datasets import alldev_dataset, channel_groups, stats_path
    from train.checks import assert_no_holdout
    from train.train_ngafid import config_from_constants, fit, load_constants

    build = build or default_build
    root, runs_root = Path(root), Path(runs_root)
    spec = final_specs(root)[key]
    rid = RUN_ID.format(key=key)
    run_dir = runs_root / rid
    final_json = run_dir / "final.json"
    if final_json.exists():
        rec = json.loads(final_json.read_text(encoding="utf-8"))
        if rec.get("key") != key or rec.get("epochs") != epochs or bool(rec.get("smoke")) != bool(smoke):
            raise Stop(f"{final_json} is of another run (key {rec.get('key')!r}, epochs {rec.get('epochs')!r}, smoke {rec.get('smoke')!r}); this run is key {key!r}, epochs {epochs}, smoke {smoke}. Nothing was changed.")
        log(f"{rid}: complete (final.json exists). Skipped.")
        return rec
    if run_dir.exists() and not (run_dir / "config.yaml").exists():
        raise Stop(f"{run_dir} exists but has no config.yaml. I do not delete it. Remove it by hand or send me 'ls -la {run_dir}'.")

    groups = channel_groups(store)
    dev = sorted(int(i) for i in store.dev)
    ids = dev[:SMOKE_FLIGHTS] if smoke else dev
    ds = alldev_dataset(store, ids, stats_dir=stats_dir)  # stops unless the statistics file lists exactly the DEV flights; refuses a HOLDOUT flight
    assert_no_holdout(ds.ids, store)
    if ds.ids != ids or len(ds) != len(ids):
        raise Stop("the dataset does not hold exactly the flights that were asked for.")
    stats_file = Path(stats_path("alldev", stats_dir=stats_dir))

    cfg = config_from_constants(spec["batch_size"], seed=SEED, lr=spec["lr"], constants=load_constants(root / "configs" / "plan_constants.yaml"),
                                max_epochs=int(epochs), num_workers=int(num_workers))
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    sizes = {g: len(ix) for g, ix in groups.items()}
    set_seed(SEED)
    model = build(spec["model"], sizes, backend)
    if not (run_dir / "config.yaml").exists():
        RunLog(rid, {
            "task": "P10.1", "decision": "DEC-74", "key": key, "model": spec["model"], "kind": "alldev", "fit_config": asdict(cfg),
            "model_config": getattr(model, "config", None), "n_train": len(ds), "epochs": int(epochs), "epochs_file": EPOCHS_FILE,
            "stats_file": str(stats_file.name), "stats_sha256": sha256_file(stats_file), "smoke": bool(smoke), "device": str(device),
        }, root=runs_root)
    log(f"{rid}: {len(ds)} flights, {epochs} epochs, batch {cfg.batch_size}, lr {cfg.lr:g}, device {device}" + (" (SMOKE: not a model)" if smoke else ""))

    res = fit(model, ds, None, groups, cfg, run_dir, device=device, log=log)
    if res["epochs_run"] != int(epochs) or res["stop_reason"] != "max_epochs":
        raise Stop(f"{rid}: the fit ended after {res['epochs_run']} epochs with stop reason {res['stop_reason']!r}; expected {epochs} epochs and 'max_epochs'. final.json is not written.")

    final_pt = run_dir / "final.pt"
    save_atomic({k: v.detach().to("cpu").contiguous().clone() for k, v in model.state_dict().items()}, final_pt)
    err = reload_check(spec["model"], model, build, sizes, backend, final_pt, ds, groups, device)
    if not err <= RELOAD_TOL:
        raise Stop(f"{rid}: a model loaded from final.pt differs from the trained model (relative error {err:.3e}, limit {RELOAD_TOL:.0e}). final.json is not written. Send me the output.")
    hist = res["history"]
    rec = {
        "schema": FINAL_SCHEMA, "key": key, "run_id": rid, "model": spec["model"], "n_params": res["n_params"], "smoke": bool(smoke),
        "epochs": int(epochs), "epochs_run": res["epochs_run"], "steps": res["steps"], "seed": SEED, "lr": cfg.lr, "batch_size": cfg.batch_size,
        "n_flights": len(ds), "early_stop": False, "val": None, "stats_file": f"data/stats/{stats_file.name}", "stats_sha256": sha256_file(stats_file),
        "epochs_file": EPOCHS_FILE, "weights_file": "final.pt", "weights_sha256": sha256_file(final_pt), "weights_bytes": final_pt.stat().st_size,
        "train_loss_first_epoch": hist[0]["train_loss"], "train_loss_last_epoch": hist[-1]["train_loss"],
        "train_gpu_hours": res["train_gpu_hours"], "peak_gpu_mb": res["peak_gpu_mb"], "reload_check_rel_err": err,
    }
    write_json_once(final_json, rec)
    log(f"{rid}: DONE. {res['epochs_run']} epochs, {res['train_gpu_hours']:.2f} h, loss {rec['train_loss_first_epoch']:.4f} -> {rec['train_loss_last_epoch']:.4f}, weights sha256 {rec['weights_sha256'][:16]}")
    return rec


# ---------------------------------------------------------------------------------------------- status
def run_states(runs_root, epochs=None):
    out = []
    for key in KEYS:
        d = Path(runs_root) / RUN_ID.format(key=key)
        if (d / "final.json").exists():
            r = json.loads((d / "final.json").read_text(encoding="utf-8"))
            out.append((d.name, "complete", f"{r['epochs_run']} of {r['epochs']} epochs, {r['train_gpu_hours']:.2f} GPU h, weights sha256 {r['weights_sha256'][:16]}"))
        elif (d / "last.pt").exists():
            ck = torch.load(d / "last.pt", map_location="cpu", weights_only=False)
            out.append((d.name, "partial", f"{ck['state']['epoch']} of {epochs if epochs else '?'} epochs done"))
        elif (d / "config.yaml").exists():
            out.append((d.name, "started", "no epoch finished yet"))
        else:
            out.append((d.name, "todo", ""))
    return out


# ---------------------------------------------------------------------------------------------- command line
def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="all", choices=["all", *KEYS])
    ap.add_argument("--smoke", action="store_true", help=f"{SMOKE_FLIGHTS} flights, 1 epoch, into a new runs/_smoke_p10_<time>/ folder; makes no model")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--runs-root", default="runs")
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--backend", default="auto", choices=["auto", "fused", "ref"])
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    root = Path(REPO_ROOT)
    base = Path(args.runs_root)
    base = base if base.is_absolute() else root / base
    try:
        if args.status:
            epochs = None
            try:
                epochs = epochs_from_file(root)
            except Stop as e:
                print(f"note: {e}")
            for name, st, extra in run_states(base, epochs):
                print(f"{name:<24} {st:<9} {extra}")
            return 0
        epochs = 1 if args.smoke else epochs_from_file(root)
        device = args.device
        if device == "auto" and not torch.cuda.is_available():
            raise Stop("no GPU is visible to torch. A fit on the CPU would take days. Check 'nvidia-smi', or pass --device cpu on purpose.")
        runs_root = base / f"_smoke_p10_{time.strftime('%Y%m%d_%H%M%S', time.gmtime())}" if args.smoke else base
        from data import ngafid as ng

        store = ng.NgafidStore()
        keys = KEYS if args.model == "all" else (args.model,)
        t0 = time.time()
        for key in keys:
            train_one(key, root=root, runs_root=runs_root, store=store, epochs=epochs, smoke=args.smoke, backend=args.backend,
                      device=None if device == "auto" else device, num_workers=args.num_workers)
        label = "SMOKE done (plumbing only; no model was made)" if args.smoke else "the final fits are complete"
        print(f"{label}. {(time.time() - t0) / 3600:.2f} h this session.")
        for name, st, extra in run_states(runs_root, epochs):
            print(f"{name:<24} {st:<9} {extra}")
    except Stop as e:
        print(f"STOP: {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
