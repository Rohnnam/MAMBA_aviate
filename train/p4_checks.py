"""P4 checks on real data and the real GPU.   python -m train.p4_checks --sub A     (or --sub B, C, D, E)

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
Sub-step C (phase-conditioned delta, model "A3" = A2 + e_p in every block of both stacks) writes docs/results/P4C_checks.json:
    G4C.1  Parallel output equals step output with the phase input (fp32, relative error <= TOL_REL_EQUIV), on the same 5 real DEV flights as G4A.3.
           Rule (fixed before the run): e_p is set to random values first (normal, sd 2.0, seed 0). With e_p = 0 the check would not test the phase path.
           The output must also differ from the e_p = 0 output by more than 100 times the worst parallel-step error (the bias has an effect that
           is far above the numerical error). The sd 2.0 and the factor 100 were chosen on synthetic data at init, before any real run.
    G4C.2  After one backward pass on a real batch of 8 DEV flights (e_p = 0, fp32), every e_p table has a finite, non-zero gradient.
    G4C.3  With e_p = 0 the output of A3 equals the output of A2 (same seed, so the same other weights), parallel mode, same 5 flights, <= TOL_REL_EQUIV.
           A3 uses the custom path with the phase input. A2 uses the original fast path of mamba_ssm.
    R4C.1  Record: epoch time of A3 divided by epoch time of A2. 20 training steps each (epochs 2 to 5, epoch 1 is warm-up), same flights, same batch size.
    FB4C.1 Record: it applies only if A3 uses the pure-PyTorch scan (scan_ref) and R4C.1 > 4. A3 on the GPU uses selective_scan_fn of mamba_ssm.
Sub-step D (Mamba-2 option, `ssm: mamba2`, models "A2_mamba2" and "A3_mamba2") writes docs/results/P4D_checks.json:
    G4D.1  The plan gate. A3_mamba2 (two-stack + SWA + phase-delta + Mamba-2 blocks): parallel output equals step output (fp32, relative error <= TOL_REL_EQUIV)
           on the same 5 real DEV flights as G4A.3. The rule of G4C.1 applies unchanged: e_p random (sd 2.0, seed 0), and its effect above 100 times the
           worst parallel-step error. Parallel mode is the fused Mamba-2 (Mamba2Phase) on a GPU. Step mode is the reference step path.
    G4D.2  Own addition (PLAN P4D.2 says e_p has the size of the number of heads): every e_p table has shape (6, nheads) with nheads = d_inner / headdim,
           and after one backward pass on a real batch of 8 DEV flights (e_p = 0, fp32) every table has a finite non-zero gradient (the rule of G4C.2).
    G4D.3  Own addition (the rule of G4C.3 for Mamba-2): with e_p = 0, A3_mamba2 equals A2_mamba2 (same seed, same other weights), parallel mode, <= TOL_REL_EQUIV.
    I4D.1  Record: 20 training steps of A3_mamba2 with train_ngafid.fit at batch size 16, then 8, then 4 if it does not fit. Peak GPU memory.
    R4D.1  Record: epoch time of A3_mamba2 divided by epoch time of A3 (same rule as R4C.1), at the first batch size that fits both.
           (Measured in the first run, with the default kernels. See the note on fp32 below.)
fp32 in G4D: the Triton kernels of Mamba-2 (mamba_chunk_scan_combined) use TF32 for their matrix products by default on this GPU. That gives a relative error of about
1.6e-3 against the reference scan in float32, with no error in the step path (probe, DEC-35). G4D runs with TRITON_F32_DEFAULT=ieee, so that the kernels
compute in real fp32, as the gate says. `--sub D` refuses to run without it. The records I4D.1 and R4D.1 are not made in this run: they must be
measured with the settings of training (default kernels, bf16), so they are taken from the first run (P4D_checks_run1.json).
G4D.2 and G4D.3 are not in the plan. They test what P4D.2 and P4C.1 imply for Mamba-2. If one fails, P4D is not done.
Sub-step E (stream mode and state, models.streaming) writes docs/results/P4E_checks.json. Model A3 (two-stack + SWA + phase-delta, e_p random as in G4C.1, so the
phase path matters), DEV flights as above. A bundle is the state of one flight: SSM and conv state per block, the SWA ring buffers, the running sum and count for R, and
the state of the phase machine (data.phases.PhaseMachine). Rows come with the raw AltMSL, IAS, VSpd of the flight, and the phase of each step is made by PhaseMachine.step.
    G4E.1  Stream equals parallel: R from the bundle after the last step equals the parallel R (fp32, relative error <= TOL_REL_EQUIV), and the last logits too,
           on the same 5 real DEV flights. Also: the phase ids made while streaming are identical to the phase ids of the training path (exact).
    G4E.2  Serialize, deserialize (into a second StreamingModel of the same model) in the middle of each flight, then continue: the final bundle and R are exactly
           equal (bit for bit) to the run without the break.
    G4E.3  The serialized size is the same after 1,000, 5,000 and 20,000 steps (the first flight, repeated to make 20,000 steps). Sizes at 0 and 1 step are recorded.
    R4E.1  Record: the size in bytes of a serialized bundle for A3 at d_model 64 and 128, and for the Mamba-2 variants (state sizes only).
Flights are DEV flights only (the TRAIN part of DEV fold 0, numpy default_rng(0), sorted ids). HOLDOUT is never read (R14).
The check functions below take a model and tensors, so tests can run them on synthetic data.
"""
from __future__ import annotations

import argparse
import json
import math
import os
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


def _phase_tables(model):
    return {n: p for n, p in model.named_parameters() if n.endswith("dt_phase")}


EFFECT_OVER_ERROR = 100.0  # G4C.1: the effect of e_p must be at least this many times the worst parallel-step error
E_P_SD = 2.0


def check_g4c1(model, flights, tol, log=None, scale=E_P_SD, seed=0, label="G4C.1"):
    """Parallel equals step with the phase input, with a random e_p. The model is changed: its e_p stays random."""
    dev = next(model.parameters()).device
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in _phase_tables(model).values():
            p.zero_()
        h0, _ = model.encode(flights[0])
        for p in _phase_tables(model).values():
            p.copy_((scale * torch.randn(p.shape, generator=g)).to(dev))
        h1, _ = model.encode(flights[0])
    res = check_g4a3(model, flights, tol, log=log, label=label)
    effect = rel_err(h1, h0)
    res["effect_rel_err"] = effect
    res["e_p_sd"] = scale
    res["phases_in_flights"] = sorted({int(v) for f in flights for v in torch.unique(f["phase"][f["length_mask"]]).tolist()})
    worst = max(res["max_rel_err"].values())
    res["effect_over_worst_error"] = effect / max(worst, 1e-12)
    res["pass"] = bool(res["pass"] and effect > EFFECT_OVER_ERROR * worst)
    return res


def check_g4c2(model, inputs):
    """One backward pass with e_p = 0. Every e_p table has a finite, non-zero gradient."""
    was_training = model.training
    model.train()
    tables = _phase_tables(model)
    with torch.no_grad():
        for p in tables.values():
            p.zero_()
    model.zero_grad(set_to_none=True)
    out = model(inputs)
    (out["binary_logit"].sum() + out["issue_logits"].sum()).backward()
    norms = {n: (float(p.grad.norm()) if p.grad is not None else None) for n, p in tables.items()}
    present = sorted({int(v) for v in torch.unique(inputs["phase"][inputs["length_mask"]]).tolist()})
    ok = bool(tables) and all(v is not None and math.isfinite(v) and v > 0.0 for v in norms.values())
    model.zero_grad(set_to_none=True)
    model.train(was_training)
    return {"pass": bool(ok), "n_tables": len(tables), "grad_norms": norms, "phases_in_batch": present}


def check_g4c3(model_without, model_with, flights, tol, log=None, label="G4C.3"):
    """With e_p = 0 the model with phase-delta equals the model without. The other weights must be equal (same seed)."""
    pw, pp = dict(model_without.named_parameters()), dict(model_with.named_parameters())
    weights_equal = all(n in pp and torch.equal(pw[n], pp[n]) for n in pw) and set(pp) - set(pw) == set(_phase_tables(model_with))
    bias_zero = all(float(p.abs().sum()) == 0.0 for p in _phase_tables(model_with).values())
    worst = {"h": 0.0, "R": 0.0, "binary_logit": 0.0, "issue_logits": 0.0}
    for n, inp in enumerate(flights, 1):
        if log:
            log(f"{label}: flight {n} of {len(flights)}, {int(inp['length_mask'].sum())} steps")
        with torch.no_grad():
            h0, _ = model_without.encode(inp)
            h1, _ = model_with.encode(inp)
            o0, o1 = model_without(inp), model_with(inp)
        worst["h"] = max(worst["h"], rel_err(h1, h0))
        for k in ("R", "binary_logit", "issue_logits"):
            worst[k] = max(worst[k], rel_err(o1[k], o0[k]))
    ok = weights_equal and bias_zero and all(math.isfinite(v) and v <= tol for v in worst.values())
    return {"pass": bool(ok), "tolerance": tol, "n_flights": len(flights), "weights_equal": bool(weights_equal), "bias_zero": bool(bias_zero), "max_rel_err": worst}


def check_g4d1(model, flights, tol, log=None, scale=E_P_SD, seed=0):
    """G4D.1. The rule of G4C.1 on the Mamba-2 model with all components."""
    return check_g4c1(model, flights, tol, log=log, scale=scale, seed=seed, label="G4D.1")


def check_g4d2(model, inputs):
    """G4D.2. e_p has one entry per head (and per phase) in every block, and a non-zero gradient after one backward pass (the rule of G4C.2)."""
    cfg = model.config
    heads = (cfg["expand"] * cfg["d_model"]) // cfg["headdim"] if cfg["ssm"] == "mamba2" else None
    tables = _phase_tables(model)
    shapes = {n: list(p.shape) for n, p in tables.items()}
    shape_ok = bool(tables) and heads is not None and all(sh == [cfg["n_phases"], heads] for sh in shapes.values())
    grad = check_g4c2(model, inputs)
    return {"pass": bool(shape_ok and grad["pass"]), "ssm": cfg["ssm"], "nheads": heads, "shapes_ok": bool(shape_ok),
            "n_tables": grad["n_tables"], "grad_norms": grad["grad_norms"], "phases_in_batch": grad["phases_in_batch"]}


def check_g4d3(model_without, model_with, flights, tol, log=None):
    """G4D.3. The rule of G4C.3 on the Mamba-2 models."""
    return check_g4c3(model_without, model_with, flights, tol, log=log, label="G4D.3")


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


SMOKE_EPOCH_SKIP = 1  # epoch 1 is warm-up. R4C.1 uses the mean time of epochs 2 to 5.


def _smoke_fit(tt, build_model, RunLog, groups, sizes, backend, tr, dev, name, bs, tag, task="R4C.1"):
    from utils.seed import set_seed

    cfg = tt.config_from_constants(bs, seed=0, max_steps=SMOKE_STEPS, max_epochs=SMOKE_STEPS)
    log, run_id = _open_runlog(RunLog, tag, {"task": task, "model": name, "flights": tr.ids, "fit_config": cfg.__dict__, "device": str(dev)})
    set_seed(0)
    model = build_model(name, sizes, backend=backend)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    fit = tt.fit(model, tr, None, groups, cfg, log.dir, device=dev)
    times = [r.get("train_seconds", r["seconds"]) for r in fit["history"]][SMOKE_EPOCH_SKIP:]
    return {"model": name, "batch_size": bs, "steps": fit["steps"], "epochs_timed": len(times), "mean_epoch_seconds": float(np.mean(times)),
            "losses_finite": bool(all(math.isfinite(v) for v in fit["step_losses"])), "peak_gpu_mb": fit["peak_gpu_mb"], "run_dir": run_id}


def run_sub_c(n_flights=5, out="docs/results/P4C_checks.json", device="auto"):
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
    chosen = pick_flights(all_train, n=max(n_flights, 8), seed=0)
    assert_no_holdout(chosen, store)

    one = []
    for fid in chosen[:n_flights]:
        tr.ids = [fid]
        one.append(make_inputs(next(iter(make_loader(tr, 1, shuffle=False))), groups, dev))
    tr.ids = chosen[:8]
    batch8 = make_inputs(next(iter(make_loader(tr, 8, shuffle=False))), groups, dev)
    all_ph = [int(v) for f in one + [batch8] for v in torch.unique(f["phase"][f["length_mask"]]).tolist()]
    if min(all_ph) < 0 or max(all_ph) >= 6:
        raise RuntimeError(f"phase ids outside 0..5 in the check flights: {sorted(set(all_ph))}")

    def fresh(name):
        set_seed(0)
        return build_model(name, sizes, backend=backend).to(dev).eval()

    res = {"sub": "C", "model": "A3", "device": str(dev), "backend": fresh("A3").backend, "checks": {}, "records": {}}
    m3 = fresh("A3")
    res["n_params"] = m3.n_params
    res["checks"]["G4C.1"] = check_g4c1(m3, one, tol, log=lambda m: print(m, flush=True))
    res["checks"]["G4C.1"]["flight_ids"] = chosen[:n_flights]
    print("G4C.1 done", flush=True)
    res["checks"]["G4C.2"] = check_g4c2(fresh("A3"), batch8)
    print("G4C.2 done", flush=True)
    res["checks"]["G4C.3"] = check_g4c3(fresh("A2"), fresh("A3"), one, tol, log=lambda m: print(m, flush=True))
    print("G4C.3 done", flush=True)
    del m3
    res["pass"] = all(c["pass"] for c in res["checks"].values())

    # R4C.1 and FB4C.1. Records, not gates. Batch size of A0 first, then 8.
    tr.ids = pick_flights(all_train, n=G4A4_FLIGHTS, seed=0)
    assert_no_holdout(tr.ids, store)
    attempts = []
    for bs in [batch_size_for("A0"), 8]:
        try:
            a2 = _smoke_fit(tt, build_model, RunLog, groups, sizes, backend, tr, dev, "A2", bs, "P4C_time_A2")
            a3 = _smoke_fit(tt, build_model, RunLog, groups, sizes, backend, tr, dev, "A3", bs, "P4C_time_A3")
            ratio = a3["mean_epoch_seconds"] / a2["mean_epoch_seconds"]
            res["records"]["R4C.1"] = {"epoch_time_ratio_A3_over_A2": ratio, "A2": a2, "A3": a3, "batch_size": bs, "attempts": attempts}
            break
        except Exception as e:  # a record. It does not change a gate.
            attempts.append({"batch_size": bs, "error": f"{type(e).__name__}: {str(e)[:300]}"})
            if dev.type == "cuda":
                import gc

                gc.collect()
                torch.cuda.empty_cache()
    else:
        res["records"]["R4C.1"] = {"error": attempts[-1]["error"], "attempts": attempts}
    uses_scan_ref = res["backend"] == "ref"
    ratio = res["records"]["R4C.1"].get("epoch_time_ratio_A3_over_A2")
    res["records"]["FB4C.1"] = {"uses_scan_ref": uses_scan_ref, "ratio": ratio, "trigger": bool(uses_scan_ref and ratio is not None and ratio > 4),
                                "note": "applies only if A3 uses scan_ref and R4C.1 > 4"}
    path = Path(out)
    path = path if path.is_absolute() else REPO_ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    for k, v in res["checks"].items():
        print(f"{k}: {'PASS' if v['pass'] else 'FAIL'}  " + json.dumps({a: b for a, b in v.items() if a not in ('pass', 'flight_ids', 'lengths')}))
    print("R4C.1 (record):", json.dumps(res["records"]["R4C.1"]))
    print("FB4C.1 (record):", json.dumps(res["records"]["FB4C.1"]))
    print("P4C:", "ALL PASS" if res["pass"] else "FAIL")
    return res


F32_ENV = "TRITON_F32_DEFAULT"
F32_REQUIRED = "ieee"


def require_fp32_kernels(environ=None):
    """G4D compares fp32 paths. The Triton kernels of Mamba-2 must compute in real fp32, not TF32 (DEC-35). Set before the process starts."""
    environ = os.environ if environ is None else environ
    got = environ.get(F32_ENV)
    if got != F32_REQUIRED:
        raise RuntimeError(f"G4D needs {F32_ENV}={F32_REQUIRED} (real fp32 in the Triton kernels). It is {got!r}. "
                           f"Run:  {F32_ENV}={F32_REQUIRED} python -m train.p4_checks --sub D")


def run_sub_d(n_flights=5, out="docs/results/P4D_checks.json", device="auto"):
    require_fp32_kernels()
    from data import ngafid as ng
    from data.datasets import channel_groups, fold_datasets, make_loader
    from models.registry import build_model
    from train import train_ngafid as tt
    from train.checks import assert_no_holdout, check_fold
    from train.g31_overfit import pick_flights
    from train.inputs import make_inputs
    from utils.runlog import REPO_ROOT

    dev = torch.device("cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device))
    backend = "auto" if dev.type == "cuda" else "ref"  # the fused mixer needs CUDA tensors
    tol = tt.load_constants()["architecture"][REL_TOL_KEY]
    store = ng.NgafidStore()
    check_fold(store, "dev", 0)
    groups = channel_groups(store)
    sizes = {g: len(ix) for g, ix in groups.items()}
    tr, _ = fold_datasets(store, "dev", 0)
    all_train = list(tr.ids)
    chosen = pick_flights(all_train, n=max(n_flights, 8), seed=0)
    assert_no_holdout(chosen, store)

    one = []
    for fid in chosen[:n_flights]:
        tr.ids = [fid]
        one.append(make_inputs(next(iter(make_loader(tr, 1, shuffle=False))), groups, dev))
    tr.ids = chosen[:8]
    batch8 = make_inputs(next(iter(make_loader(tr, 8, shuffle=False))), groups, dev)

    def fresh(name):
        from utils.seed import set_seed

        set_seed(0)
        return build_model(name, sizes, backend=backend).to(dev).eval()

    m3 = fresh("A3_mamba2")
    res = {"sub": "D", "model": "A3_mamba2", "device": str(dev), "backend": m3.backend, "n_params": m3.n_params,
           "mamba2": {k: m3.config[k] for k in ("ssm", "d_state", "headdim", "d_model", "expand", "d_conv")}, "checks": {}, "records": {}}
    res["checks"]["G4D.1"] = check_g4d1(m3, one, tol, log=lambda m: print(m, flush=True))
    res["checks"]["G4D.1"]["flight_ids"] = chosen[:n_flights]
    print("G4D.1 done", flush=True)
    del m3
    res["checks"]["G4D.2"] = check_g4d2(fresh("A3_mamba2"), batch8)
    print("G4D.2 done", flush=True)
    res["checks"]["G4D.3"] = check_g4d3(fresh("A2_mamba2"), fresh("A3_mamba2"), one, tol, log=lambda m: print(m, flush=True))
    print("G4D.3 done", flush=True)
    res["pass"] = all(c["pass"] for c in res["checks"].values())

    # I4D.1 and R4D.1 are not made here. With real fp32 kernels the timing and the memory are not those of training. They are in P4D_checks_run1.json.
    res["records"] = {"note": "I4D.1 and R4D.1 were measured in the first run (default kernels, bf16, as in training): docs/results/P4D_checks_run1.json"}
    res["triton_f32_default"] = os.environ.get(F32_ENV)
    path = Path(out)
    path = path if path.is_absolute() else REPO_ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    for k, v in res["checks"].items():
        print(f"{k}: {'PASS' if v['pass'] else 'FAIL'}  " + json.dumps({a: b for a, b in v.items() if a not in ('pass', 'flight_ids', 'lengths')}))
    print("P4D:", "ALL PASS" if res["pass"] else "FAIL")
    return res


# ---------------------------------------------------------------------------------------------- sub-step E: stream mode and state
def _randomize_e_p(model, scale=E_P_SD, seed=0):
    dev = next(model.parameters()).device
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in _phase_tables(model).values():
            p.copy_((scale * torch.randn(p.shape, generator=g)).to(dev))


def stream_flight(sm, inp, raw, bundle=None, start=0, stop=None, rows=None):
    """Feed the steps start..stop-1 of one flight to a StreamingModel. inp: batch-1 input dict. raw: (T, 3) raw AltMSL, IAS, VSpd (NaN = missing).
    Returns (bundle, last output, list of phase ids)."""
    n = int(inp["length_mask"].sum())
    stop = n if stop is None else stop
    bundle = sm.new_bundle() if bundle is None else bundle
    out, phases = None, []
    for i in range(start, stop):
        row = {k: v[:, i] for k, v in inp.items() if k.startswith(("x_", "m_"))}
        row["raw_phase"] = torch.as_tensor(np.asarray(raw[i], dtype=np.float64))
        out, bundle = sm.step(row, bundle)
        phases.append(out["phase"])
    return bundle, out, phases


def check_g4e1(sm, flights, tol, log=None):
    """flights: list of (inp, raw). The streamed R and the last logits against the parallel ones, and the streamed phases against inp['phase']."""
    model = sm.model
    worst = {"R": 0.0, "binary_logit": 0.0, "issue_logits": 0.0}
    phases_equal = True
    for n, (inp, raw) in enumerate(flights, 1):
        if log:
            log(f"G4E.1: flight {n} of {len(flights)}, {int(inp['length_mask'].sum())} steps")
        with torch.no_grad():
            par = model(inp)
        bundle, out, phases = stream_flight(sm, inp, raw)
        r = sm.finalize(bundle)
        worst["R"] = max(worst["R"], rel_err(r, par["R"]))
        for k in ("binary_logit", "issue_logits"):
            worst[k] = max(worst[k], rel_err(out[k], par[k]))
        if model.phase_delta:
            want = inp["phase"][0, : len(phases)].cpu().tolist()
            phases_equal = phases_equal and phases == want
    ok = all(math.isfinite(v) and v <= tol for v in worst.values()) and phases_equal
    return {"pass": bool(ok), "tolerance": tol, "n_flights": len(flights), "max_rel_err": worst, "phases_equal_to_training_path": bool(phases_equal),
            "lengths": [int(f[0]["length_mask"].sum()) for f in flights]}


def check_g4e2(sm, sm_other, flights, cut=0.5):
    """Break each flight at the fraction `cut`: serialize, deserialize with sm_other (a second StreamingModel of the same model), continue.
    The final bundle and R must be exactly equal to the run without the break."""
    from models.streaming import same_bundle

    exact, sizes, cuts = True, [], []
    for inp, raw in flights:
        n = int(inp["length_mask"].sum())
        k = max(1, int(n * cut))
        whole, _, _ = stream_flight(sm, inp, raw)
        part, _, _ = stream_flight(sm, inp, raw, stop=k)
        data = sm.serialize(part)
        back = sm_other.deserialize(data)
        rest, _, _ = stream_flight(sm_other, inp, raw, bundle=back, start=k)
        same = same_bundle(whole, rest) and torch.equal(sm.finalize(whole).cpu(), sm_other.finalize(rest).cpu())
        exact = exact and bool(same)
        sizes.append(len(data))
        cuts.append(k)
    return {"pass": bool(exact), "n_flights": len(flights), "cut_steps": cuts, "serialized_bytes": sizes, "rule": "final bundle and R bit for bit equal"}


G4E3_STEPS = (1000, 5000, 20000)


def check_g4e3(sm, inp, raw, steps=G4E3_STEPS, log=None):
    """One flight repeated until the longest step count. The serialized size at each count must be the same."""
    n = int(inp["length_mask"].sum())
    sizes = {0: len(sm.serialize(sm.new_bundle()))}
    bundle = sm.new_bundle()
    done = 0
    for target in (1, *steps):
        while done < target:
            i = done % n
            row = {k: v[:, i] for k, v in inp.items() if k.startswith(("x_", "m_"))}
            row["raw_phase"] = torch.as_tensor(np.asarray(raw[i], dtype=np.float64))
            _, bundle = sm.step(row, bundle)
            done += 1
        sizes[target] = len(sm.serialize(bundle))
        if log:
            log(f"G4E.3: {target} steps, {sizes[target]} bytes")
    gated = [sizes[t] for t in steps]
    return {"pass": bool(len(set(gated)) == 1), "steps": list(steps), "bytes": {str(k): v for k, v in sizes.items()},
            "same_as_zero_bundle": bool(len(set(sizes.values())) == 1), "flight_steps": n}


def variant_of(model, **changes):
    """A new FleetState with the config of `model`, with some values changed (R4E.1: d_model 128)."""
    from models.fleetstate import FleetState

    c = model.config
    kw = dict(group_sizes=c["group_sizes"], d_model=c["d_model"], l_c=c["l_c"], l_h=c["l_h"], d_state=c["d_state"], d_conv=c["d_conv"],
              expand=c["expand"], n_issue=c["n_issue"], backend=c["backend"], swa_after=c["swa_after"], swa_window=c["swa_window"],
              swa_heads=c["swa_heads"], name=c["model"], phase_delta=c["phase_delta"], ssm=c["ssm"])
    if c["ssm"] == "mamba2":
        kw["headdim"] = c["headdim"]
    kw.update(changes)
    return FleetState(**kw)


def record_r4e1(models, phase_config):
    """{label: bytes} of a serialized zero bundle. Every tensor of a bundle has a fixed shape (G4E.3), so this is the size at any step."""
    from models.streaming import StreamingModel

    out = {}
    for label, m in models.items():
        sm = StreamingModel(m, phase_config)
        out[label] = len(sm.serialize(sm.new_bundle()))
    return out


def run_sub_e(n_flights=5, out="docs/results/P4E_checks.json", device="auto"):
    from data import ngafid as ng
    from data.datasets import channel_groups, fold_datasets, make_loader
    from models.registry import build_model
    from models.streaming import StreamingModel
    from train import train_ngafid as tt
    from train.checks import assert_no_holdout, check_fold
    from train.g31_overfit import pick_flights
    from train.inputs import make_inputs
    from utils.runlog import REPO_ROOT
    from utils.seed import set_seed

    dev = torch.device("cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device))
    backend = "auto" if dev.type == "cuda" else "ref"
    tol = tt.load_constants()["architecture"][REL_TOL_KEY]
    store = ng.NgafidStore()
    check_fold(store, "dev", 0)
    groups = channel_groups(store)
    sizes = {g: len(ix) for g, ix in groups.items()}
    tr, _ = fold_datasets(store, "dev", 0)
    chosen = pick_flights(list(tr.ids), n=max(n_flights, 8), seed=0)
    assert_no_holdout(chosen, store)

    flights = []
    for fid in chosen[:n_flights]:
        tr.ids = [fid]
        inp = make_inputs(next(iter(make_loader(tr, 1, shuffle=False))), groups, dev)
        fl = store.load(fid)
        raw = np.stack([np.where(fl.nan_mask[:, c], np.nan, fl.x[:, c]) for c in tr.phase_cols], axis=1).astype(np.float64)
        if raw.shape[0] != int(inp["length_mask"].sum()):
            raise ValueError(f"flight {fid}: the raw phase columns have {raw.shape[0]} rows, the model input {int(inp['length_mask'].sum())}")
        flights.append((inp, raw))

    set_seed(0)
    model = build_model("A3", sizes, backend=backend).to(dev).eval()
    _randomize_e_p(model)
    sm = StreamingModel(model, tr.phase_config)
    sm_other = StreamingModel(model, tr.phase_config)
    log = lambda m: print(m, flush=True)  # noqa: E731
    res = {"sub": "E", "model": "A3", "device": str(dev), "backend": model.backend, "n_params": model.n_params, "checks": {}, "records": {},
           "phase_logic_rev": tr.phase_config.logic_rev}
    res["checks"]["G4E.1"] = check_g4e1(sm, flights, tol, log=log)
    res["checks"]["G4E.1"]["flight_ids"] = chosen[:n_flights]
    print("G4E.1 done", flush=True)
    res["checks"]["G4E.2"] = check_g4e2(sm, sm_other, flights)
    print("G4E.2 done", flush=True)
    res["checks"]["G4E.3"] = check_g4e3(sm, *flights[0], log=log)
    print("G4E.3 done", flush=True)
    res["pass"] = all(c["pass"] for c in res["checks"].values())

    cases = {"A3_d64": model, "A3_d128": variant_of(model, d_model=128).to(dev).eval()}
    try:
        cases["A3_mamba2_d64"] = build_model("A3_mamba2", sizes, backend=backend).to(dev).eval()
        cases["A3_mamba2_d128"] = variant_of(cases["A3_mamba2_d64"], d_model=128).to(dev).eval()
    except Exception as e:  # a record, not a gate
        res["records"]["mamba2_note"] = f"not measured: {type(e).__name__}: {e}"
    res["records"]["R4E.1_bytes_per_serialized_bundle"] = record_r4e1(cases, tr.phase_config)
    path = Path(out)
    path = path if path.is_absolute() else REPO_ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    for k, v in res["checks"].items():
        print(f"{k}: {'PASS' if v['pass'] else 'FAIL'}  " + json.dumps({a: b for a, b in v.items() if a not in ('pass', 'flight_ids', 'lengths')}))
    print("R4E.1:", json.dumps(res["records"]["R4E.1_bytes_per_serialized_bundle"]))
    print("P4E:", "ALL PASS" if res["pass"] else "FAIL")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sub", required=True, choices=["A", "B", "C", "D", "E"])
    ap.add_argument("--n-flights", type=int, default=5)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args(argv)
    if a.sub == "D":
        try:
            require_fp32_kernels()
        except RuntimeError as e:
            print("STOP: " + str(e))
            return 2
    out = a.out or f"docs/results/P4{a.sub}_checks.json"
    res = {"A": run_sub_a, "B": run_sub_b, "C": run_sub_c, "D": run_sub_d, "E": run_sub_e}[a.sub](a.n_flights, out, a.device)
    return 0 if res["pass"] else 3


if __name__ == "__main__":
    sys.exit(main())
