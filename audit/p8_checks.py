"""G8.1 to G8.4 as a command. The gates of P8.A.

    python -m audit.p8_checks --synthetic     # G8.1, G8.2, G8.3 on made-up data (no repository data, no GPU)
    python -m audit.p8_checks --g84           # G8.4 on 20 flights of DEV fold 0 with the F* fold-0 seed-0 weights (laptop, GPU)
    python -m audit.p8_checks --synthetic --g84

Writes docs/results/P8A_checks.json (schema p8a_checks/1); each run updates its own gates and keeps the others.

G8.1  Identical profiles give D = 0, and the pair with the minimum D is selected on a synthetic set.
G8.2  Excess overlap on synthetic data: the label along the top principal direction gives z > 3; the label orthogonal to the top 3
      directions gives |z| < 2.
G8.3  R_eff of a synthetic covariance with known eigenvalues equals the analytic value (difference <= 1e-6).
G8.4  Integrated-gradients completeness on 20 flights: |sum of attributions - (logit(x) - logit(baseline))| <= IG_COMPLETENESS_TOL * |logit(x)
      - logit(baseline)| for every one of the 20. DEC-60 (fix attempt 1 under R11): one run with Gauss-Legendre quadrature and IG_STEPS_FALLBACK
      (64) nodes; the earlier failed run (midpoint rule, 32 and 64 steps, DEC-59 (f)) stays in the record under "previous_attempts". If the run
      fails the result is "R11" and the script exits with 1; nothing further is tried without the user. The 20 flights: numpy default_rng(0).choice
      of the sorted ids of the VAL part of DEV fold 0, 20 without replacement, whatever the label (DEC-59 (f)). Extra record (not in the PLAN,
      not a gate, DEC-60 (e)): m of the same 20 flights with the midpoint rule and 512 steps next to m of the run.
Exit code 0 only when every gate that was run passed.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from audit import attribution as at
from audit import excess_overlap as eo
from audit import matched_pairs as mp
from audit import p8_constants as pc
from audit import p8_synth as sy
from audit import preconditions as pre

SCHEMA = "p8a_checks/1"
N_G84 = 20


# ------------------------------------------------------------------------------------------------ G8.1 to G8.3
def gate_g81():
    c = pc.constants()
    n = 32
    b, _ = sy.profiles(5, 5, n=n, seed=4)
    perm = np.array([3, 0, 4, 1, 2])
    a = np.empty_like(b)
    a[perm] = b
    oat_b = np.array([10.0, 12.0, 14.0, 16.0, 18.0])
    oat_a = np.empty(5)
    oat_a[perm] = oat_b
    dur_b = np.array([3000.0, 3500.0, 4000.0, 4500.0, 5000.0])
    dur_a = np.empty(5)
    dur_a[perm] = dur_b
    dist = mp.combine(mp.dtw_table(b, a), oat_b, oat_a, dur_b, dur_a, sigma_oat=5.0, sigma_dur=1000.0, n_points=n)
    d_ident = dist[np.arange(5), perm]
    sel = mp.select_pairs(dist, c["MATCH_KEEP_QUANTILE"])
    ok = bool(np.all(d_ident == 0.0) and np.array_equal(sel["j"], perm) and np.all(sel["dmin"] == 0.0))
    return {"id": "G8.1", "ok": ok, "D_identical_pairs": d_ident.tolist(), "selected_columns": sel["j"].tolist(), "expected_columns": perm.tolist()}


def gate_g82():
    c = pc.constants()
    s, y, _ = sy.states_with_label(direction=0, seed=11)
    top = eo.excess_overlap(s, y, c["OVERLAP_K"], c["N_PERM_AUDIT"], seed=0)
    s, y, _ = sy.states_with_label(direction=12, seed=12)
    orth = eo.excess_overlap(s, y, c["OVERLAP_K"], c["N_PERM_AUDIT"], seed=0)
    ok = bool(top["z"] > 3 and abs(orth["z"]) < 2)
    return {"id": "G8.2", "ok": ok, "z_label_in_top_direction": float(top["z"]), "z_label_orthogonal_to_top_3": float(orth["z"]),
            "O_top": float(top["O"]), "O_orthogonal": float(orth["O"])}


def gate_g83():
    eig = np.array([9.0, 4.0, 2.0, 1.0, 0.5, 0.25])
    p = eig / eig.sum()
    want = float(np.exp(-np.sum(p * np.log(p))))
    s = sy.exact_covariance_states(eig, n=60, seed=1)
    got = float(pre.effective_rank(s))
    diff = abs(got - want)
    return {"id": "G8.3", "ok": bool(diff <= 1e-6), "R_eff": got, "analytic": want, "abs_diff": diff}


# ------------------------------------------------------------------------------------------------ G8.4
def pick_flights(val_ids, n=N_G84):
    ids = np.array(sorted(int(i) for i in val_ids), dtype=np.int64)
    return [int(i) for i in np.random.default_rng(0).choice(ids, size=n, replace=False)]


def run_ig_flights(item_of, flights, ig_one, steps, tol):
    """ig_one(item, steps) -> result dict of integrated gradients (attribution.integrated_gradients_batched format).
    Returns the list of per-flight records and whether all passed."""
    rows = []
    for mi in flights:
        item = item_of(mi)
        res = ig_one(item, steps)
        rows.append({
            "master_index": int(mi), "y_binary": int(item["y_binary"]), "T": int(item["x"].shape[0]), "logit_x": res["logit_x"],
            "logit_base": res["logit_base"], "delta": res["delta"], "sum_attr": res["sum_attr"],
            "abs_error": abs(res["sum_attr"] - res["delta"]), "rel_error": res["rel_error"],
            "ok": bool(at.completeness_ok(res, tol)), "m": at.monitoring_share(res["attr"]),
        })
    return rows, all(r["ok"] for r in rows)


M_REF_STEPS = 512  # reference for the extra record on m (midpoint rule)


def attempt_history(previous):
    """The failed G8.4 entries that came before this run, oldest first. `previous`: the G8.4 entry of the record on disk, or None."""
    if not previous or previous.get("ok"):
        return []
    older = list(previous.get("previous_attempts", []))
    return older + [{k: v for k, v in previous.items() if k != "previous_attempts"}]


def m_reference_rows(item_of, flights, ig_ref, steps, rows):
    """Extra record (not in the PLAN, not a gate): m of every flight with the reference rule, next to m of the gate run (rows)."""
    out = []
    for mi, r in zip(flights, rows):
        res = ig_ref(item_of(mi), steps)
        mr = at.monitoring_share(res["attr"])
        both = np.isfinite(r["m"]) and np.isfinite(mr)
        out.append({"master_index": int(mi), "m": r["m"], "m_ref": mr, "abs_diff": float(abs(r["m"] - mr)) if both else float("nan")})
    return out


def gate_g84(root, chunk=4, log=print, previous=None):
    """G8.4 after DEC-60: one run with the quadrature rule and node count of audit.p8_constants.ig_settings() on the 20 flights of DEC-59 (f)."""
    import torch

    from audit import p8_model as m
    from data import ngafid as ng
    from data.datasets import channel_groups, fold_datasets
    from train.checks import assert_no_holdout

    c = pc.constants()
    tol = float(c["IG_COMPLETENESS_TOL"])
    rule, nodes = pc.ig_settings()
    hist = attempt_history(previous)
    store = ng.NgafidStore()
    groups = channel_groups(store)
    _, va = fold_datasets(store, "dev", 0)
    assert_no_holdout(va.ids, store)
    flights = pick_flights(va.ids)
    spec = m.fstar_spec(root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = m.load_model(m.run_dir_of(root, spec, 0), device)
    for p in model.parameters():
        p.requires_grad_(False)  # the gradient is taken with respect to the input only
    model.eval()
    log(f"G8.4 (fix attempt {len(hist)} of FIX_ATTEMPTS_MAX): {len(flights)} flights of DEV fold 0 VAL, device {device}, tolerance {tol}, rule {rule}, {nodes} nodes")

    def make_ig(rule_):
        def ig_one(item, steps):
            x = m.group_arrays(item, groups)
            fb = at.torch_fn_batch(m.ig_logit_fn(model, item, groups, device), device=device, dtype=torch.float32)
            return at.integrated_gradients_batched(fb, x, steps, chunk=chunk, rule=rule_)

        return ig_one

    t0 = time.time()
    rows, ok = run_ig_flights(va.item, flights, make_ig(rule), nodes, tol)
    out = {"id": "G8.4", "flights": flights, "tolerance": tol, "device": str(device), "chunk": chunk, "rule": rule, "steps": nodes, "fix_attempt": len(hist),
           "previous_attempts": hist, "ok": bool(ok), "used_steps": nodes, "fallback_used": False, "n_ok": int(sum(r["ok"] for r in rows)),
           "seconds": time.time() - t0, "per_flight": rows,
           "max_rel_error": float(np.nanmax([r["rel_error"] for r in rows])) if rows else None}
    log(f"G8.4 with {rule} {nodes} nodes: {out['n_ok']}/{len(rows)} flights pass; max relative error {out['max_rel_error']:.4f}; {out['seconds']:.0f} s")
    if not ok:
        out["verdict"] = "R11"
    t0 = time.time()
    mref = m_reference_rows(va.item, flights, make_ig("midpoint"), M_REF_STEPS, rows)
    d = np.array([r["abs_diff"] for r in mref], dtype=np.float64)
    out["m_reference"] = {"note": "extra record, not in the PLAN, not a gate (DEC-60 e)", "rule": "midpoint", "steps": M_REF_STEPS, "per_flight": mref,
                          "max_abs_diff": float(np.nanmax(d)) if np.isfinite(d).any() else None, "median_abs_diff": float(np.nanmedian(d)) if np.isfinite(d).any() else None,
                          "seconds": time.time() - t0}
    log(f"extra, not a gate: m with {rule} {nodes} against m with midpoint {M_REF_STEPS}: max |difference| {out['m_reference']['max_abs_diff']}, median {out['m_reference']['median_abs_diff']}; {out['m_reference']['seconds']:.0f} s")
    return out


# ------------------------------------------------------------------------------------------------ record
def merge_record(path, gates):
    path = Path(path)
    cur = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"schema": SCHEMA, "gates": {}}
    if cur.get("schema") != SCHEMA:
        raise ValueError(f"{path}: schema {cur.get('schema')!r}, expected {SCHEMA!r}")
    for g in gates:
        cur["gates"][g["id"]] = g
    cur["ok"] = all(g.get("ok") for g in cur["gates"].values())
    cur["gates_present"] = sorted(cur["gates"])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(cur, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return cur


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--g84", action="store_true")
    ap.add_argument("--root", default=None)
    ap.add_argument("--record", default="docs/results/P8A_checks.json")
    ap.add_argument("--chunk", type=int, default=4, help="interpolation points per forward and backward pass in G8.4 (halved on GPU memory errors)")
    args = ap.parse_args(argv)
    if not (args.synthetic or args.g84):
        ap.error("give --synthetic and/or --g84")
    root = Path(args.root) if args.root else None
    if root is None:
        from utils.runlog import REPO_ROOT

        root = Path(REPO_ROOT)
    log = lambda s: print(s, flush=True)  # noqa: E731
    gates = []
    if args.synthetic:
        gates += [gate_g81(), gate_g82(), gate_g83()]
        for g in gates:
            log(f"{g['id']}: {'PASS' if g['ok'] else 'FAIL'}")
    if args.g84:
        rec = root / args.record
        g0 = json.loads(rec.read_text(encoding="utf-8")).get("gates", {}).get("G8.4") if rec.is_file() else None
        g = gate_g84(root, args.chunk, log, previous=g0)
        gates.append(g)
        log(f"G8.4: {'PASS' if g['ok'] else 'FAIL' + (' (' + g['verdict'] + ')' if g.get('verdict') else '')}")
    cur = merge_record(root / args.record, gates)
    log(f"record: {root / args.record}  gates {cur['gates_present']}  all ok: {cur['ok']}")
    return 0 if all(g["ok"] for g in gates) else 1


if __name__ == "__main__":
    sys.exit(main())
