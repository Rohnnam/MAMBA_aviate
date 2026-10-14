"""P3.7. Batch-size search.

Rule (PLAN P3.7, DEC-26): the batch size is the largest of BATCH_SIZE_CANDIDATES (32, 16, 8, 4) for which the proxy model trains
without an out-of-memory error on the longest DEV flight. The test batch is B copies of that flight. This is the worst case of a
padded batch: every flight has the longest length. Each trial runs 3 optimizer steps (forward, loss, backward, clip, AdamW step) in bf16 autocast.
Proxy model (PLAN P3.7): 1 Mamba-1 stack, 6 blocks, d_model 128 (models.vanilla.A0 with those two values; the heads are as in A0).
If even 4 fails, FB3.1 applies (block-mean downsampling by 2 for all runs). This script does not apply it.

    python -m train.batch_size_search                       # P3.7, writes docs/results/P3_7_batch_size.json
    python -m train.batch_size_search --model InceptionTime --candidates 16 --out docs/results/P3_9_inception_memory.json
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import torch

from train import inputs as tin
from train import losses as tl
from utils.runlog import REPO_ROOT

PROXY = {"d_model": 128, "n_blocks": 6}
DEFAULT_OUT = "docs/results/P3_7_batch_size.json"


def is_oom(e):
    return isinstance(e, torch.cuda.OutOfMemoryError) or (isinstance(e, RuntimeError) and "out of memory" in str(e).lower())


def search(candidates, attempt):
    """Try the candidates in the order given. Returns (chosen or None, list of trial dicts). Stops at the first success."""
    trials = []
    for b in candidates:
        t = attempt(int(b))
        trials.append(t)
        if t["ok"]:
            return int(b), trials
    return None, trials


def try_batch_size(model_fn, batch, groups, device, steps=3, lr=1e-3, precision="bf16"):
    """One trial. `batch` is the collated batch (B flights). Returns a dict with ok, peaks in MB, seconds per step, error."""
    device = torch.device(device)
    B = int(batch["length"].numel())
    res = {"batch_size": B, "ok": False, "peak_alloc_mb": None, "peak_reserved_mb": None, "seconds_per_step": None, "error": None}
    model = opt = out = loss = inp = None
    try:
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        model = model_fn().to(device)
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        inp = tin.make_inputs(batch, GROUPS_HOLDER["groups"], device)
        yb, yc = tin.make_targets(batch, device)
        times = []
        for _ in range(int(steps)):
            t0 = time.time()
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(precision == "bf16")):
                out = model(inp)
            loss, _ = tl.fleet_loss(out, yb, yc)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            times.append(time.time() - t0)
        if not torch.isfinite(loss):
            raise FloatingPointError("loss is not finite")
        res["ok"] = True
        res["seconds_per_step"] = sum(times[1:] or times) / len(times[1:] or times)  # the first step includes the warm-up
    except Exception as e:  # noqa: BLE001
        if not is_oom(e):
            raise
        res["error"] = "out of memory"
    finally:
        if device.type == "cuda":
            res["peak_alloc_mb"] = torch.cuda.max_memory_allocated(device) / 2**20
            res["peak_reserved_mb"] = torch.cuda.max_memory_reserved(device) / 2**20
        del model, opt, out, loss, inp
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return res


GROUPS_HOLDER = {"groups": None}  # set by run(); try_batch_size reads it (keeps the signature small for the tests)


def longest_dev_flight(store):
    """(master_index, header length) of the longest DEV flight. Ties: the smallest id."""
    best = max(((int(store.headers[int(i)].length), -int(i)) for i in store.dev))
    return -best[1], best[0]


def run(model_name="proxy", candidates=None, out=DEFAULT_OUT, steps=3, device="auto", log=print):
    from data import ngafid as ng
    from data.datasets import alldev_dataset, channel_groups, collate_ngafid
    from models.registry import build_model, load_constants
    from models.vanilla import A0

    c = load_constants()
    cands = [int(b) for b in (candidates or c["training"]["BATCH_SIZE_CANDIDATES"])]
    if candidates is None and cands != sorted(cands, reverse=True):
        raise ValueError("BATCH_SIZE_CANDIDATES must be in descending order")
    dev = torch.device("cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device))
    store = ng.NgafidStore()
    groups = channel_groups(store)
    GROUPS_HOLDER["groups"] = groups
    sizes = {g: len(ix) for g, ix in groups.items()}
    mi, header_len = longest_dev_flight(store)
    ds = alldev_dataset(store, [mi])
    item = ds.item(mi)
    real_len = int(item["x"].shape[0])
    if real_len != header_len:
        log(f"note: the header says {header_len} steps for flight {mi}, the cache has {real_len}. The cache length is used.")
    if model_name == "proxy":
        model_fn = lambda: A0(sizes, d_model=PROXY["d_model"], n_blocks=PROXY["n_blocks"], d_state=c["architecture"]["D_STATE"],  # noqa: E731
                              d_conv=c["architecture"]["D_CONV"], expand=c["architecture"]["EXPAND"], backend="auto")
    else:
        model_fn = lambda: build_model(model_name, sizes, backend="auto")  # noqa: E731

    def attempt(b):
        batch = collate_ngafid([item] * b)
        t = try_batch_size(model_fn, batch, groups, dev, steps=steps)
        log(f"batch size {b}: {'ok' if t['ok'] else t['error']}" + (f", peak {t['peak_alloc_mb']:.0f} MB allocated" if t["peak_alloc_mb"] is not None else ""))
        return t

    chosen, trials = search(cands, attempt)
    gpu = torch.cuda.get_device_name(0) if dev.type == "cuda" else None
    total = torch.cuda.get_device_properties(0).total_memory / 2**20 if dev.type == "cuda" else None
    result = {
        "task": "P3.7", "model": model_name, "proxy": PROXY if model_name == "proxy" else None, "candidates": cands, "steps_per_trial": steps,
        "longest_dev_flight": {"master_index": mi, "header_length": header_len, "cache_length": real_len},
        "device": str(dev), "gpu": gpu, "gpu_total_mb": total, "precision": "bf16 autocast", "trials": trials, "chosen": chosen,
        "fb3_1_needed": chosen is None,
    }
    path = Path(out)
    path = path if path.is_absolute() else REPO_ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    log(f"chosen: {chosen}. Written: {path}")
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="proxy")
    ap.add_argument("--candidates", default=None, help="comma list, descending. Default: BATCH_SIZE_CANDIDATES")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args(argv)
    cands = [int(x) for x in a.candidates.split(",")] if a.candidates else None
    r = run(a.model, cands, a.out, a.steps, a.device)
    return 0 if r["chosen"] is not None else 2


if __name__ == "__main__":
    raise SystemExit(main())
