"""P4 checks on real data and the real GPU.   python -m train.p4_checks --sub A     (or --sub B)

Sub-step A (two-stack partition, model "A1") writes docs/results/P4A_checks.json. The checks are:
    G4A.1  The heads get only health-stack tensors (forward hooks, on one real batch of DEV flights).
    G4A.2  The operational channel indices are not in the raw health-stack input (the channel file and one real batch).
    G4A.3  Parallel output equals step output (relative error <= TOL_REL_EQUIV, fp32) on N real DEV flights. All steps, the
           final R, and the logits. Parallel mode uses the fused mixer on a GPU. Step mode uses the reference step path.
    G4A.4  The model trains for 100 steps with train/train_ngafid.py and the loss decreases.
           Rule (fixed before the run): mean loss of the last 10 steps < mean loss of the first 10 steps.
Sub-step B (sliding-window attention, model "A2") writes docs/results/P4B_checks.json. The checks are:
    G4B.1  SWA parallel output equals step output on random input of length 3W. Relative error <= TOL_REL_EQUIV (fp32).
           Rule (fixed before the run): both the layer output and the attention branch (output minus input) must be within it.
           The layer has the weights of the A2 layer (seed 0), with the qkv weights times 4, so that the attention is not flat.
    G4B.2  Locality: a change to the input at step p does not change the output at any step t >= p + W (difference <= 1e-6).
           It is tested in parallel mode and in step mode. A control must also pass: the output at steps p ... p + W - 1 does change.
    G4B.3  The full model A2 (A1 + SWA): parallel output equals step output on the same real DEV flights as G4A.3 (the check of G4A.3).
    I4B.1  Record, not a gate: 20 training steps of A2 with train_ngafid.fit at the batch size of A0 (16), then 8, then 4 if it does not fit.
           It records the first batch size that fits, the loss and the peak GPU memory. An error is recorded, not raised.
Flights are DEV flights only (the TRAIN part of DEV fold 0, numpy default_rng(0), sorted ids). HOLDOUT is never read (R14).
The check functions below take a model and tensors, so tests can run them on synthetic data.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

REL_TOL_KEY = "TOL_REL_EQUIV"
G4A4_STEPS = 100
G4A4_FLIGHTS = 64
G4A4_WINDOW = 10


def rel_err(a, b):
    a = a.detach().float().cpu()
    b = b.detach().float().cpu()
    return float((a - b).abs().max() / (b.abs().max() + 1e-8))


# ---------------------------------------------------------------------------------------------- check functions
def check_g4a1(model, inputs):
    """Forward hooks: the input of both heads equals the pooled health-stack output, and no context-stack tensor."""
    from models.vanilla import A0

    seen = {}
    hooks = [
        model.health_norm.register_forward_hook(lambda m, i, o: seen.__setitem__("health", o.detach())),
        model.ctx_norm.register_forward_hook(lambda m, i, o: seen.__setitem__("ctx", o.detach())),
        model.binary_head.register_forward_pre_hook(lambda m, a: seen.__setitem__("bin", a[0].detach())),
        model.issue_head.register_forward_pre_hook(lambda m, a: seen.__setitem__("iss", a[0].detach())),
    ]
    try:
        with torch.no_grad():
            model(inputs)
    finally:
        for h in hooks:
            h.remove()
    want = A0.pool(seen["health"], inputs["length_mask"])
    same = torch.equal(seen["bin"], want) and torch.equal(seen["iss"], want)
    differs_from_ctx = not torch.allclose(seen["bin"], A0.pool(seen["ctx"], inputs["length_mask"]))
    widths = model.binary_head.in_features == model.d_model and model.issue_head.in_features == model.d_model
    ok = bool(same and differs_from_ctx and widths)
    return {"pass": ok, "heads_input_equals_pooled_health_output": bool(same), "differs_from_pooled_context_output": bool(differs_from_ctx),
            "head_input_width_is_d_model": bool(widths)}


def check_g4a2(model, inputs, groups):
    """groups: {group: LongTensor of channel indices} (data.datasets.channel_groups)."""
    health_idx = {int(i) for g in model.config["health_raw_groups"] for i in groups[g].tolist()}
    op_idx = {int(i) for i in groups["operational"].tolist()}
    disjoint = not (health_idx & op_idx)
    raw = model.health_raw_input(inputs)
    alt = dict(inputs)
    alt["x_operational"] = inputs["x_operational"] + 3.0
    alt["m_operational"] = ~inputs["m_operational"]
    unchanged = bool(torch.equal(model.health_raw_input(alt), raw))
    names_ok = "operational" not in model.config["health_raw_groups"]
    return {"pass": bool(disjoint and unchanged and names_ok), "indices_disjoint": bool(disjoint), "raw_input_unchanged_by_operational": unchanged,
            "operational_not_in_config": bool(names_ok), "n_health_channels": len(health_idx), "n_operational_channels": len(op_idx)}


def check_g4a3(model, flights, tol, log=None, label="G4A.3"):
    """flights: list of input dicts with batch size 1. Returns a result with the largest relative error of each kind."""
    worst = {"h": 0.0, "R": 0.0, "binary_logit": 0.0, "issue_logits": 0.0}
    for n, inp in enumerate(flights, 1):
        if log:
            log(f"{label}: flight {n} of {len(flights)}, {int(inp['length_mask'].sum())} steps")
        with torch.no_grad():
            h_par, _ = model.encode(inp)
            out_par = model(inp)
            h_str, out_str = model.run_stream(inp)
        worst["h"] = max(worst["h"], rel_err(h_str, h_par))
        for k in ("R", "binary_logit", "issue_logits"):
            worst[k] = max(worst[k], rel_err(out_str[k], out_par[k]))
    ok = all(math.isfinite(v) and v <= tol for v in worst.values())
    return {"pass": bool(ok), "tolerance": tol, "n_flights": len(flights), "max_rel_err": worst,
            "lengths": [int(f["length_mask"].sum()) for f in flights]}


G4B2_ABS = 1e-6
SMOKE_STEPS = 20


def _open_runlog(runlog_cls, base, meta):
    """RunLog does not reuse a run id. A crashed earlier attempt leaves its directory, so take the first id that is free."""
    rid, k = base, 1
    while True:
        try:
            return runlog_cls(rid, meta, root="runs"), rid
        except FileExistsError:
            k += 1
            rid = f"{base}_r{k}"


def check_g4b1(swa, tol, seed=0, batch=2):
    """SWA parallel output equals step output on random input of length 3W."""
    w, d = swa.window, swa.d_model
    dev = swa.qkv.weight.device
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(batch, 3 * w, d, generator=g).to(dev)
    with torch.no_grad():
        par = swa(x)
        dense = swa.forward_dense(x)
        st = swa.init_state(batch, dev)
        ys = []
        for t in range(3 * w):
            y, st = swa.step(x[:, t], st)
            ys.append(y)
        stp = torch.stack(ys, dim=1)
    e_out, e_branch = rel_err(stp, par), rel_err(stp - x, par - x)
    e_dense = rel_err(par, dense)
    ok = all(math.isfinite(v) and v <= tol for v in (e_out, e_branch, e_dense))
    return {"pass": bool(ok), "tolerance": tol, "length": 3 * w, "window": w, "rel_err_output": e_out, "rel_err_attention_branch": e_branch,
            "rel_err_parallel_vs_dense_reference": e_dense}


def check_g4b2(swa, tol=G4B2_ABS, p=5, seed=0, batch=2):
    """Locality. A change at step p does not change the output at any step t >= p + W (parallel mode and step mode)."""
    w, d = swa.window, swa.d_model
    dev = swa.qkv.weight.device
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(batch, 3 * w, d, generator=g).to(dev)
    alt = x.clone()
    alt[:, p] += 10.0
    with torch.no_grad():
        par_a, par_b = swa(x), swa(alt)
        outs = []
        for inp in (x, alt):
            st = swa.init_state(batch, dev)
            ys = []
            for t in range(3 * w):
                y, st = swa.step(inp[:, t], st)
                ys.append(y)
            outs.append(torch.stack(ys, dim=1))
    far = slice(p + w, None)
    near = slice(p, p + w)
    d_par = float((par_a[:, far] - par_b[:, far]).abs().max())
    d_step = float((outs[0][:, far] - outs[1][:, far]).abs().max())
    c_par = float((par_a[:, near] - par_b[:, near]).abs().max())
    c_step = float((outs[0][:, near] - outs[1][:, near]).abs().max())
    ok = d_par <= tol and d_step <= tol and c_par > tol and c_step > tol
    return {"pass": bool(ok), "tolerance": tol, "changed_step": p, "window": w, "max_diff_at_t_ge_p_plus_W_parallel": d_par,
            "max_diff_at_t_ge_p_plus_W_step": d_step, "control_max_diff_inside_window_parallel": c_par, "control_max_diff_inside_window_step": c_step}


def loss_decreases(losses, window=G4A4_WINDOW):
    """The G4A.4 rule: mean of the last `window` losses < mean of the first `window` losses. All losses finite."""
    if len(losses) < 2 * window or not all(math.isfinite(v) for v in losses):
        return False, float("nan"), float("nan")
    first, last = float(np.mean(losses[:window])), float(np.mean(losses[-window:]))
    return bool(last < first), first, last


# ---------------------------------------------------------------------------------------------- run on real data
def run_sub_a(n_flights=5, out="docs/results/P4A_checks.json", device="auto"):
    from data import ngafid as ng
    from data.datasets import channel_groups, fold_datasets, make_loader
    from models.registry import build_model
    from train import train_ngafid as tt
    from train.batch_sizes import batch_size_for
    from train.checks import assert_no_holdout, check_fold
    from train.g31_overfit import pick_flights
    from train.inputs import make_inputs
    from utils.runlog import REPO_ROOT, RunLog
    from utils.seed import set_seed

    dev = torch.device("cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device))
    backend = "auto" if dev.type == "cuda" else "ref"  # the fused mixer needs CUDA tensors
    const = tt.load_constants()["architecture"][REL_TOL_KEY]
    store = ng.NgafidStore()
    check_fold(store, "dev", 0)
    groups = channel_groups(store)
    sizes = {g: len(ix) for g, ix in groups.items()}
    tr, _ = fold_datasets(store, "dev", 0)
    all_train = list(tr.ids)
    flights = {}

    set_seed(0)
    model = build_model("A1", sizes, backend=backend).to(dev).eval()
    chosen = pick_flights(all_train, n=max(n_flights, 8), seed=0)
    assert_no_holdout(chosen, store)
    tr.ids = chosen
    loader = make_loader(tr, 8, shuffle=False)
    batch = next(iter(loader))
    inp8 = make_inputs(batch, groups, dev)
    res = {"sub": "A", "model": "A1", "device": str(dev), "backend": model.backend, "n_params": model.n_params, "checks": {}}
    res["checks"]["G4A.1"] = check_g4a1(model, inp8)
    res["checks"]["G4A.2"] = check_g4a2(model, inp8, groups)
    one = []
    for fid in chosen[:n_flights]:
        tr.ids = [fid]
        one.append(make_inputs(next(iter(make_loader(tr, 1, shuffle=False))), groups, dev))
    res["checks"]["G4A.3"] = check_g4a3(model, one, const, log=lambda m: print(m, flush=True))
    res["checks"]["G4A.3"]["flight_ids"] = chosen[:n_flights]

    # G4A.4
    tr.ids = pick_flights(all_train, n=G4A4_FLIGHTS, seed=0)
    assert_no_holdout(tr.ids, store)
    bs = batch_size_for("A0")
    cfg = tt.config_from_constants(bs, seed=0, max_steps=G4A4_STEPS, max_epochs=G4A4_STEPS)
    log = RunLog("P4A_g4a4_A1", {"task": "G4A.4", "model": "A1", "flights": tr.ids, "fit_config": cfg.__dict__, "device": str(dev)}, root="runs")
    set_seed(0)
    model = build_model("A1", sizes, backend=backend)
    fit = tt.fit(model, tr, None, groups, cfg, log.dir, device=dev)
    ok, first, last = loss_decreases(fit["step_losses"])
    res["checks"]["G4A.4"] = {"pass": bool(ok and fit["steps"] == G4A4_STEPS), "steps": fit["steps"], "batch_size": bs,
                              "mean_first_10": first, "mean_last_10": last, "rule": f"mean of last {G4A4_WINDOW} step losses < mean of first {G4A4_WINDOW}",
                              "seconds": sum(r["seconds"] for r in fit["history"]), "run_dir": "P4A_g4a4_A1"}
    res["pass"] = all(c["pass"] for c in res["checks"].values())
    log.write_metrics({"task": "G4A.4", **res["checks"]["G4A.4"]})
    path = Path(out)
    path = path if path.is_absolute() else REPO_ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    for k, v in res["checks"].items():
        print(f"{k}: {'PASS' if v['pass'] else 'FAIL'}  " + json.dumps({a: b for a, b in v.items() if a not in ('pass', 'flight_ids', 'lengths')}))
    print("P4A:", "ALL PASS" if res["pass"] else "FAIL")
    return res


def run_sub_b(n_flights=5, out="docs/results/P4B_checks.json", device="auto"):
    import copy

    from data import ngafid as ng
    from data.datasets import channel_groups, fold_datasets, make_loader
    from models.registry import build_model
    from train import train_ngafid as tt
    from train.batch_sizes import batch_size_for
    from train.checks import assert_no_holdout, check_fold
    from train.g31_overfit import pick_flights
    from train.inputs import make_inputs
    from utils.runlog import REPO_ROOT, RunLog
    from utils.seed import set_seed

    dev = torch.device("cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device))
    backend = "auto" if dev.type == "cuda" else "ref"  # the fused mixer needs CUDA tensors
    tol = tt.load_constants()["architecture"][REL_TOL_KEY]
    store = ng.NgafidStore()
    check_fold(store, "dev", 0)
    groups = channel_groups(store)
    sizes = {g: len(ix) for g, ix in groups.items()}
    tr, _ = fold_datasets(store, "dev", 0)
    all_train = list(tr.ids)

    set_seed(0)
    model = build_model("A2", sizes, backend=backend).to(dev).eval()
    res = {"sub": "B", "model": "A2", "device": str(dev), "backend": model.backend, "n_params": model.n_params,
           "swa": {k: model.config[k] for k in ("swa_after", "swa_window", "swa_heads")}, "swa_memory_version": 2, "checks": {}, "records": {}}
    layer = copy.deepcopy(model.swa_layers[0]).eval()
    with torch.no_grad():
        layer.qkv.weight.mul_(4.0)
    res["checks"]["G4B.1"] = check_g4b1(layer, tol)
    print("G4B.1 done", flush=True)
    res["checks"]["G4B.2"] = check_g4b2(layer)
    print("G4B.2 done", flush=True)

    chosen = pick_flights(all_train, n=max(n_flights, 8), seed=0)
    assert_no_holdout(chosen, store)
    one = []
    for fid in chosen[:n_flights]:
        tr.ids = [fid]
        one.append(make_inputs(next(iter(make_loader(tr, 1, shuffle=False))), groups, dev))
    res["checks"]["G4B.3"] = check_g4a3(model, one, tol, log=lambda m: print(m, flush=True), label="G4B.3")
    res["checks"]["G4B.3"]["flight_ids"] = chosen[:n_flights]

    # I4B.1. A record, not a gate. It tries the batch size of A0 first (DEC-26), then smaller ones (BATCH_SIZE_CANDIDATES), and records the first that fits.
    tr.ids = pick_flights(all_train, n=G4A4_FLIGHTS, seed=0)
    assert_no_holdout(tr.ids, store)
    attempts = []
    for bs in [batch_size_for("A0"), 8, 4]:
        if any(a["batch_size"] == bs for a in attempts):
            continue
        run_id = None
        try:
            if dev.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(dev)
            cfg = tt.config_from_constants(bs, seed=0, max_steps=SMOKE_STEPS, max_epochs=SMOKE_STEPS)
            log, run_id = _open_runlog(RunLog, "P4B_smoke_A2", {"task": "I4B.1", "model": "A2", "flights": tr.ids, "fit_config": cfg.__dict__, "device": str(dev)})
            set_seed(0)
            m2 = build_model("A2", sizes, backend=backend)
            fit = tt.fit(m2, tr, None, groups, cfg, log.dir, device=dev)
            attempts.append({"batch_size": bs, "ok": True, "steps": fit["steps"], "losses_finite": bool(all(math.isfinite(v) for v in fit["step_losses"])),
                             "first_loss": float(fit["step_losses"][0]), "last_loss": float(fit["step_losses"][-1]), "peak_gpu_mb": fit["peak_gpu_mb"],
                             "seconds": sum(r["seconds"] for r in fit["history"]), "run_dir": run_id})
            break
        except Exception as e:  # a record. It does not change a gate.
            attempts.append({"batch_size": bs, "ok": False, "error": f"{type(e).__name__}: {str(e)[:300]}", "run_dir": run_id})
        finally:
            m2 = fit = None
            if dev.type == "cuda":
                import gc

                gc.collect()
                torch.cuda.empty_cache()
    good = [a for a in attempts if a["ok"]]
    res["records"]["I4B.1"] = {"fits_at_batch_size": good[0]["batch_size"] if good else None, "attempts": attempts,
                               **({k: good[0][k] for k in ("steps", "losses_finite", "peak_gpu_mb")} if good else {"error": attempts[-1]["error"]})}
    res["pass"] = all(c["pass"] for c in res["checks"].values())
    path = Path(out)
    path = path if path.is_absolute() else REPO_ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    for k, v in res["checks"].items():
        print(f"{k}: {'PASS' if v['pass'] else 'FAIL'}  " + json.dumps({a: b for a, b in v.items() if a not in ('pass', 'flight_ids', 'lengths')}))
    print("I4B.1 (record):", json.dumps(res["records"]["I4B.1"]))
    print("P4B:", "ALL PASS" if res["pass"] else "FAIL")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sub", required=True, choices=["A", "B"])
    ap.add_argument("--n-flights", type=int, default=5)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args(argv)
    out = a.out or f"docs/results/P4{a.sub}_checks.json"
    res = (run_sub_a if a.sub == "A" else run_sub_b)(a.n_flights, out, a.device)
    return 0 if res["pass"] else 3


if __name__ == "__main__":
    sys.exit(main())
