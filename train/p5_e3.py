"""P5.12 and R5.5, Table E3: the stream benchmark. New file. It measures; it decides nothing and tunes nothing.

    python -m train.p5_e3                 # writes docs/results/E3.md and docs/results/E3.json (about 3 to 8 minutes with a GPU)

What is measured (PLAN P5.12), for F* (the model of configs/model_fstar.yaml, stream mode through models.streaming.StreamingModel) and for the baseline of D23:
  - per-step latency in ms, batch 1, 1,000 steps, on the GPU and on the CPU (WARMUP_STEPS extra steps on a separate state are run first and not counted);
  - state bytes: F* = the serialized StateBundle (R4E.1 convention) and the tensor bytes of the bundle; the baseline = the KV cache;
  - peak GPU memory for the lengths 1,000, 4,000 and 16,000 steps (torch.cuda.max_memory_allocated above what was allocated before the run: weights and input rows).
    The CPU peak memory is not measured (a process peak cannot be reset and would mostly show the Python and torch libraries); the state bytes are exact on any device.
The baseline (D23): an untrained causal transformer, 4 layers, the same d_model as F*, a global KV cache (every past step is kept). The choices that D23 leaves open were made here
before any measurement: 4 attention heads (SWA_HEADS), a feed-forward width of 4 x d_model, RMSNorm, no positional encoding (random weights; it changes neither memory nor time),
input = the concatenated values and masks of all channels, fp32, the cache is allocated for the tested length and filled one step at a time. Weights are random for both models
(seed 0): latency and bytes do not depend on the weight values. Both run eager PyTorch in a Python loop (no CUDA graphs, no compile). F* uses the step path of the locked model.
The numbers are those of this machine and this code. They are not a bound for a tuned implementation of either model.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.vanilla import GROUP_ORDER, RMSNorm
from utils.runlog import REPO_ROOT

LATENCY_STEPS = 1000
WARMUP_STEPS = 50
LENGTHS = (1000, 4000, 16000)
N_ROWS = 1000  # input rows made once and reused in turn
BASE_LAYERS, BASE_HEADS, BASE_FFN = 4, 4, 4  # D23: 4 layers. The heads and the width are the choices described in the module text.
MB = 2 ** 20


# ---------------------------------------------------------------------------------------------- the baseline of D23
class _Block(nn.Module):
    def __init__(self, d, mult):
        super().__init__()
        self.norm1, self.qkv, self.out = RMSNorm(d), nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.norm2, self.up, self.down = RMSNorm(d), nn.Linear(d, mult * d), nn.Linear(mult * d, d)

    def mlp(self, h):
        return self.down(F.gelu(self.up(self.norm2(h))))


class CausalTransformer(nn.Module):
    """Causal transformer with a global KV cache. forward(x) is the parallel mode, step(x, cache) the stream mode. The two must agree (a test checks it)."""

    def __init__(self, n_in, d_model=64, n_layers=BASE_LAYERS, n_heads=BASE_HEADS, ffn_mult=BASE_FFN):
        super().__init__()
        if d_model % n_heads:
            raise ValueError("d_model must be a multiple of the number of heads")
        self.d, self.h, self.hd = int(d_model), int(n_heads), int(d_model) // int(n_heads)
        self.inp = nn.Linear(n_in, self.d)
        self.blocks = nn.ModuleList([_Block(self.d, ffn_mult) for _ in range(n_layers)])
        self.norm = RMSNorm(self.d)

    @property
    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, x):
        b, t, _ = x.shape
        h = self.inp(x)
        for blk in self.blocks:
            q, k, v = blk.qkv(blk.norm1(h)).view(b, t, 3, self.h, self.hd).permute(2, 0, 3, 1, 4)
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            h = h + blk.out(a.transpose(1, 2).reshape(b, t, self.d))
            h = h + blk.mlp(h)
        return self.norm(h)

    def init_cache(self, capacity, device, batch=1):
        return {"kv": torch.zeros(len(self.blocks), 2, batch, self.h, int(capacity), self.hd, device=device), "pos": 0}

    @staticmethod
    def cache_bytes(cache):
        return int(cache["kv"].numel() * cache["kv"].element_size() + 8)  # + the position counter

    def step(self, x, cache):
        """x: (B, n_in), one time step. Returns (B, d). The cache is written in place."""
        pos, kv = cache["pos"], cache["kv"]
        if pos >= kv.shape[4]:
            raise IndexError("the KV cache is full")
        b = x.shape[0]
        h = self.inp(x)
        for i, blk in enumerate(self.blocks):
            q, k, v = blk.qkv(blk.norm1(h)).view(b, 3, self.h, self.hd).unbind(1)
            kv[i, 0, :, :, pos] = k
            kv[i, 1, :, :, pos] = v
            a = F.scaled_dot_product_attention(q.unsqueeze(2), kv[i, 0, :, :, : pos + 1], kv[i, 1, :, :, : pos + 1])
            h = h + blk.out(a.reshape(b, self.d))
            h = h + blk.mlp(h)
        cache["pos"] = pos + 1
        return self.norm(h)


# ---------------------------------------------------------------------------------------------- the two runners (same interface)
class FStarRunner:
    """F* in stream mode through StreamingModel (the service path of P10)."""

    name = "F*"

    def __init__(self, model, sizes, device, n_rows=N_ROWS, seed=0):
        from models.streaming import StreamingModel

        self.model, self.device = model.eval(), device
        self.sm = StreamingModel(model)
        g = torch.Generator().manual_seed(seed)
        self.rows = [{**{f"x_{k}": torch.randn(1, sizes[k], generator=g).to(device) for k in GROUP_ORDER},
                      **{f"m_{k}": torch.zeros(1, sizes[k], dtype=torch.bool, device=device) for k in GROUP_ORDER}} for _ in range(n_rows)]
        self.bundle = None

    def start(self, capacity=None):
        self.bundle = self.sm.new_bundle()

    def release(self):
        self.bundle = None

    def step(self, i):
        _, self.bundle = self.sm.step(self.rows[i % len(self.rows)], self.bundle)

    def state_bytes(self):
        return {"serialized_bytes": len(self.sm.serialize(self.bundle)),
                "tensor_bytes": int(self.sm.tensor_bytes(self.bundle, self.sm.phase_config.field_window_s))}


class TransformerRunner:
    name = "transformer"

    def __init__(self, model, sizes, device, n_rows=N_ROWS, seed=0):
        self.model, self.device = model.eval(), device
        g = torch.Generator().manual_seed(seed)
        n = sum(sizes[k] for k in GROUP_ORDER)
        self.rows = [torch.cat([torch.randn(1, n, generator=g), torch.zeros(1, n)], dim=-1).to(device) for _ in range(n_rows)]  # values, then masks (all False)
        self.cache = None

    def start(self, capacity):
        self.cache = self.model.init_cache(capacity, self.device)

    def release(self):
        self.cache = None

    def step(self, i):
        with torch.no_grad():
            self.model.step(self.rows[i % len(self.rows)], self.cache)

    def state_bytes(self):
        b = self.model.cache_bytes(self.cache)
        return {"serialized_bytes": b, "tensor_bytes": b}


# ---------------------------------------------------------------------------------------------- measurements
def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def latency_stats(ms):
    a = np.asarray(ms, dtype=np.float64)
    return {"n_steps": int(a.size), "mean_ms": float(a.mean()), "median_ms": float(np.median(a)), "p95_ms": float(np.percentile(a, 95)), "p99_ms": float(np.percentile(a, 99)),
            "max_ms": float(a.max()), "mean_first_100_ms": float(a[:100].mean()), "mean_last_100_ms": float(a[-100:].mean()), "steps_per_second": float(1000.0 / a.mean())}


def measure_latency(runner, device, n_steps=LATENCY_STEPS, warmup=WARMUP_STEPS):
    """Each step is timed alone (the GPU is synchronized before and after). The warm-up runs on a separate state."""
    runner.start(max(warmup, 1))
    for i in range(warmup):
        runner.step(i)
    _sync(device)
    runner.start(n_steps)
    ms = []
    for i in range(n_steps):
        _sync(device)
        t0 = time.perf_counter_ns()
        runner.step(i)
        _sync(device)
        ms.append((time.perf_counter_ns() - t0) / 1e6)
    return latency_stats(ms)


def measure_memory(runner, device, length):
    """GPU only. Peak allocated memory above the baseline (weights and input rows) while the state is made and `length` steps are run.
    The state bytes are taken at step 0 and after the last step (for F* the serialized size must not change: G4E.3 on F*)."""
    if device.type != "cuda":
        raise RuntimeError("peak memory is measured on the GPU")
    runner.release()  # the state of an earlier run is freed: the baseline is the weights and the input rows only
    _sync(device)
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    runner.start(length)
    first = runner.state_bytes()
    _sync(device)
    t0 = time.perf_counter()
    for i in range(length):
        runner.step(i)
    _sync(device)
    secs = time.perf_counter() - t0
    peak = torch.cuda.max_memory_allocated(device)
    last = runner.state_bytes()
    return {"length": int(length), "peak_above_baseline_mb": (peak - base) / MB, "peak_total_mb": peak / MB, "baseline_mb": base / MB, "mean_ms_per_step": secs / length * 1000.0,
            "serialized_bytes_at_step_0": first["serialized_bytes"], "serialized_bytes": last["serialized_bytes"], "tensor_bytes": last["tensor_bytes"]}


def build_runners(sizes, device, fstar_name, backend, d_model, seed=0):
    import models.grid  # noqa: F401  registers the grid names
    from models.registry import build_model
    from utils.seed import set_seed

    set_seed(seed)
    f = build_model(fstar_name, sizes, backend=backend).to(device).eval()
    set_seed(seed)
    t = CausalTransformer(2 * sum(sizes[k] for k in GROUP_ORDER), d_model=d_model).to(device).eval()
    return FStarRunner(f, sizes, device, seed=seed), TransformerRunner(t, sizes, device, seed=seed)


def run_benchmark(sizes, fstar_name, d_model, latency_steps=LATENCY_STEPS, lengths=LENGTHS, warmup=WARMUP_STEPS, log=print):
    out = {"latency": {}, "memory": {}, "params": {}, "devices": {}, "settings": {
        "latency_steps": latency_steps, "warmup_steps": warmup, "lengths": list(lengths), "batch": 1, "dtype": "float32", "baseline": {"layers": BASE_LAYERS, "heads": BASE_HEADS, "ffn_mult": BASE_FFN, "d_model": d_model}}}
    devices = [torch.device("cpu")] + ([torch.device("cuda")] if torch.cuda.is_available() else [])
    for dev in devices:
        backend = "auto" if dev.type == "cuda" else "ref"
        f, t = build_runners(sizes, dev, fstar_name, backend, d_model)
        out["params"] = {"fstar": f.model.n_params, "transformer": t.model.n_params}
        out["devices"][dev.type] = {"fstar_backend": f.model.backend, "name": torch.cuda.get_device_name(dev) if dev.type == "cuda" else platform.processor() or platform.machine(),
                                    "torch_threads": torch.get_num_threads() if dev.type == "cpu" else None}
        for r in (f, t):
            log(f"latency {r.name} on {dev.type} ...")
            out["latency"].setdefault(r.name, {})[dev.type] = measure_latency(r, dev, latency_steps, warmup)
        if dev.type == "cuda":
            for r in (f, t):
                out["memory"][r.name] = []
                for n in lengths:
                    log(f"memory {r.name}, {n} steps ...")
                    out["memory"][r.name].append(measure_memory(r, dev, n))
            del f, t
            torch.cuda.empty_cache()
        else:
            f.start()
            out["fstar_state_bytes_at_step_0"] = f.state_bytes()
    return out


def markdown(res, g53=None):
    s, p = res["settings"], res["params"]
    L = ["# Table E3: stream benchmark (PLAN P5.12)\n",
         "Written by `python -m train.p5_e3`. Do not edit by hand. Both models have random weights (seed 0): latency and bytes do not depend on the weight values.\n",
         f"Batch 1, {s['dtype']}. Latency: {s['latency_steps']} steps, each timed alone ({s['warmup_steps']} warm-up steps on a separate state are not counted). "
         f"F* = the model of `configs/model_fstar.yaml` in stream mode (`StreamingModel.step`, the service path), {p['fstar']:,} parameters. "
         f"Baseline (D23) = untrained causal transformer, {s['baseline']['layers']} layers, d_model {s['baseline']['d_model']}, {s['baseline']['heads']} heads, "
         f"feed-forward width {s['baseline']['ffn_mult']} x d_model, global KV cache, {p['transformer']:,} parameters.\n"]
    dv = res["devices"]
    L.append("Machine: " + "; ".join(f"{k}: {v['name']}" + (f", {v['torch_threads']} torch threads" if v.get("torch_threads") else "") + f", F* mixer backend `{v['fstar_backend']}`" for k, v in dv.items()) + ".\n")
    L.append("## Per-step latency (ms)\n")
    L.append("| Model | Device | mean | median | p95 | p99 | max | mean of first 100 steps | mean of last 100 steps | steps per second |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for name, per in res["latency"].items():
        for dev, x in per.items():
            L.append(f"| {name} | {'GPU' if dev == 'cuda' else dev.upper()} | {x['mean_ms']:.3f} | {x['median_ms']:.3f} | {x['p95_ms']:.3f} | {x['p99_ms']:.3f} | {x['max_ms']:.3f} | {x['mean_first_100_ms']:.3f} | {x['mean_last_100_ms']:.3f} | {x['steps_per_second']:.0f} |")
    if res["memory"]:
        L.append("\n## State bytes and peak GPU memory by sequence length\n")
        L.append("State bytes of F* = the serialized StateBundle (as R4E.1), tensor bytes = the tensors in it. State bytes of the transformer = the KV cache. "
                 "Peak GPU memory = `torch.cuda.max_memory_allocated` above the memory held before the run (weights and input rows), while the state is made and the steps run. "
                 "The time column is the mean over the whole run of the length (one synchronization at the end), so it includes the longer attention of the later steps.\n")
        L.append("| Steps | F* serialized bytes at step 0 | F* serialized bytes after the run | F* tensor bytes | F* peak GPU MB | F* ms/step | Transformer KV cache bytes | Transformer peak GPU MB | Transformer ms/step |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for f, t in zip(res["memory"]["F*"], res["memory"]["transformer"]):
            L.append(f"| {f['length']:,} | {f['serialized_bytes_at_step_0']:,} | {f['serialized_bytes']:,} | {f['tensor_bytes']:,} | {f['peak_above_baseline_mb']:.2f} | {f['mean_ms_per_step']:.3f} | "
                     f"{t['serialized_bytes']:,} | {t['peak_above_baseline_mb']:.2f} | {t['mean_ms_per_step']:.3f} |")
    else:
        b0 = res.get("fstar_state_bytes_at_step_0")
        L.append("\nNo GPU in this run: the memory table was not measured." + (f" F* serialized StateBundle at step 0: {b0['serialized_bytes']:,} bytes ({b0['tensor_bytes']:,} bytes of tensors).\n" if b0 else "\n"))
    if g53:
        L.append(f"\n## Stream against parallel (G5.3)\n\nTrained F* weights, {g53['n_flights']} DEV flights: worst relative error of R {g53['max_rel_err']['R']:.2e}, "
                 f"of the binary logit {g53['max_rel_err']['binary_logit']:.2e}, of the issue logits {g53['max_rel_err']['issue_logits']:.2e}; tolerance {g53['tolerance']}. See `docs/results/P5_checks.json`.\n")
    L.append("\n## Notes\n")
    L.append("- Untrained models, one machine, one run of each measurement. Latency of such small models at batch 1 is probably dominated by the cost of launching many small operations from Python (not measured here). "
             "A fused or compiled implementation would change both models. These numbers describe this code, not the two architectures in general.")
    L.append("- The transformer is the baseline of D23, built here. Its heads, feed-forward width and missing positional encoding are choices (see the top of `train/p5_e3.py`); "
             "they were made before the measurement. Its cache is allocated for the tested length and filled one step at a time.")
    L.append("- The CPU peak memory is not measured. The state bytes are exact on any device.")
    L.append("- The transformer cache is allocated for the tested length, so its size at step 0 and at the end is the same number; a cache that grows with the steps would have this size at the end. "
             "The F* bundle has the same size at step 0 and after the run (G4E.3 on F*).\n")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-dir", default="docs/results")
    ap.add_argument("--latency-steps", type=int, default=LATENCY_STEPS)
    ap.add_argument("--lengths", default=",".join(str(n) for n in LENGTHS))
    a = ap.parse_args(argv)
    import yaml

    from models.registry import default_group_sizes

    cfg = yaml.safe_load((REPO_ROOT / "configs" / "model_fstar.yaml").read_text(encoding="utf-8"))
    sizes = default_group_sizes()
    res = run_benchmark(sizes, cfg["model"], int(cfg["d_model"]), a.latency_steps, tuple(int(x) for x in a.lengths.split(",")), log=lambda m: print(m, flush=True))
    res["fstar"] = {"model": cfg["model"], "d_model": int(cfg["d_model"]), "group_sizes": sizes}
    g53 = None
    pc = REPO_ROOT / "docs" / "results" / "P5_checks.json"
    if pc.is_file():
        g53 = json.loads(pc.read_text(encoding="utf-8")).get("checks", {}).get("G5.3")
        if not (g53 and "max_rel_err" in g53):
            g53 = None
    out = Path(a.out_dir)
    out = out if out.is_absolute() else REPO_ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    (out / "E3.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    (out / "E3.md").write_text(markdown(res, g53), encoding="utf-8")
    print(markdown(res, g53))
    return 0


if __name__ == "__main__":
    sys.exit(main())
