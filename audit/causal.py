"""P6.11 (R6.2). Causal check of the theta_tilde probe directions in F*-N seed 0. PLAN P6, DEC-50 (g), DEC-53.

    python -m audit.causal

Input: docs/results/PB2_plan.json, written by audit.pb1 (the process that holds theta). For each varying component j it names the health block (h1 to h3 of
F*-N seed 0) with the highest EVAL R2 of theta_tilde_j, the unit direction u of the probe in the standardized space of that block, the dev standard deviation
of each dimension, sigma (the standard deviation over dev cycles of the standardized pooled block output projected on u), and the expected sign
sign(corr(theta_j, Y)) on the dev cycles.

For each alpha in CAUSAL_ALPHAS the vector alpha * sigma * u * dev_std (raw units: the standardized shift mapped back) is added to the output of that block at
every step (a forward hook). The rest of the network runs and the RUL of every EVAL cycle is recorded. The pooling of a block is a mean over the valid
steps, so the pooled block output moves by exactly this vector. For each component: the least-squares slope of the predicted RUL against alpha (RUL per
sigma, mean over the EVAL cycles), the share of EVAL cycles whose predicted RUL is strictly monotonic in alpha with the expected sign, and the share
monotonic with the opposite sign. If the highest R2 of a component is negative, the check is still run and the record says so.

Self-check (RECORD, STOP above 0.01 RUL): alpha = 0 reproduces the RUL of the extraction (audit/extract.py) for every EVAL cycle.

This process never loads theta or X_v (G6.3): it reads the plan, the model, the model file and the representation file of F*-N seed 0, and it asserts that
data.ncmapss_analysis is not in sys.modules before and after. The numpy parts import without torch; torch and the repository modules are imported inside main.
Exit code 0: done. 2: STOP.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "FstarN_ds02_s0"
ANALYSIS_MODULE = "data.ncmapss_analysis"
EVAL_CODE = 2  # data.ncmapss.SPLIT_CODE["eval"]
BASE_TOLERANCE = 0.01  # largest |RUL(alpha = 0) - RUL of the extraction| that is accepted, in RUL cycles
PLAN_NAME = "PB2_plan.json"


class Stop(RuntimeError):
    """An input is missing or disagrees with another. P6 stops."""


# ---------------------------------------------------------------------------------------------- numpy part


def steering_vector(alpha, sigma, u, dev_std):
    """alpha * sigma * u is the shift in the standardized space. Times the dev standard deviation of each dimension, it is the shift in raw units."""
    return float(alpha) * float(sigma) * np.asarray(u, dtype=np.float64) * np.asarray(dev_std, dtype=np.float64)


def _one(alphas, preds, sign):
    a = np.asarray(alphas, dtype=np.float64)
    p = np.asarray(preds, dtype=np.float64)
    ac = a - a.mean()
    slope = (ac[:, None] * (p - p.mean(axis=0))).sum(axis=0) / (ac**2).sum()  # least-squares slope of each cycle
    d = np.diff(p, axis=0)
    return {
        "n_cycles": int(p.shape[1]), "slope_mean": float(slope.mean()), "slope_median": float(np.median(slope)),
        "share_slope_expected_sign": float((sign * slope > 0).mean()),
        "monotonic_expected": float((sign * d > 0).all(axis=0).mean()), "monotonic_opposite": float((sign * d < 0).all(axis=0).mean()),
        "mean_rul_by_alpha": p.mean(axis=1).tolist(),
    }  # fmt: skip


def summarize(alphas, preds, expected_sign, unit=None):
    """preds: (n_alpha, n_cycles) predicted RUL, alphas strictly increasing. expected_sign: +1 or -1.

    Returns the record of all cycles and, with `unit` (n_cycles,), of each unit. Monotonic = strictly monotonic over the n_alpha values."""
    a = np.asarray(alphas, dtype=np.float64)
    p = np.asarray(preds, dtype=np.float64)
    if a.ndim != 1 or p.ndim != 2 or p.shape[0] != a.shape[0] or not np.all(np.diff(a) > 0):
        raise ValueError("alphas must be strictly increasing and preds must have shape (n_alpha, n_cycles)")
    if expected_sign not in (-1, 1):
        raise ValueError("expected_sign must be +1 or -1")
    if not np.isfinite(p).all():
        raise ValueError("a predicted RUL is not finite")
    out = _one(a, p, expected_sign)
    if unit is not None:
        unit = np.asarray(unit)
        out["by_unit"] = {int(u): _one(a, p[:, unit == u], expected_sign) for u in sorted(set(unit.tolist()))}
    return out


def load_plan(path):
    p = Path(path)
    if not p.is_file():
        raise Stop(f"{p} is missing. Run python -m audit.pb1 first.")
    plan = json.loads(p.read_text(encoding="utf-8"))
    if plan.get("model_id") != MODEL_ID or not plan.get("components"):
        raise Stop(f"{p} is not the causal plan of {MODEL_ID}")
    for comp in plan["components"]:
        d = len(comp["u"])
        if not (len(comp["dev_std"]) == d and abs(float(np.linalg.norm(comp["u"])) - 1.0) < 1e-6 and comp["sigma"] > 0 and comp["expected_sign"] in (-1, 1)):
            raise Stop(f"{p}: the entry of {comp.get('component')} is not a unit direction with a sigma and a sign")
        if comp["block"] not in ("h1", "h2", "h3"):
            raise Stop(f"{p}: the block {comp['block']} of {comp['component']} is not a non-final health block")
    alphas = [float(x) for x in plan["alphas"]]
    if not np.all(np.diff(alphas) > 0) or 0.0 not in alphas:
        raise Stop(f"{p}: the alphas must be increasing and contain 0")
    return plan


# ---------------------------------------------------------------------------------------------- torch part


def steer_hook(delta):
    """Forward hook that adds `delta` (d,) to the output of a module at every step. Handles a tensor output or a tuple that starts with the tensor."""

    def fn(_module, _args, output):
        if isinstance(output, (tuple, list)):
            return (output[0] + delta,) + tuple(output[1:])
        return output + delta

    return fn


def run_steering(model, blocks, batches, plan, device):
    """batches: iterable of (positions (b,), inp). blocks: the health block modules in order (h1 is blocks[0]).

    Returns (positions (n,), base (n,), preds (n_comp, n_alpha, n)). The RUL at alpha = 0 is the base pass (no hook)."""
    import torch

    comps, alphas = plan["components"], [float(a) for a in plan["alphas"]]
    pos_all, base_all = [], []
    pred_all = [[[] for _ in alphas] for _ in comps]
    model.eval()
    with torch.no_grad():
        for pos, inp in batches:
            base = model(inp)["rul"].float().cpu().numpy()
            pos_all.append(np.asarray(pos))
            base_all.append(base)
            for j, comp in enumerate(comps):
                module = blocks[int(comp["block"][1:]) - 1]
                for ia, alpha in enumerate(alphas):
                    if alpha == 0.0:
                        pred_all[j][ia].append(base)
                        continue
                    delta = torch.as_tensor(steering_vector(alpha, comp["sigma"], comp["u"], comp["dev_std"]), dtype=torch.float32, device=device)
                    handle = module.register_forward_hook(steer_hook(delta))
                    try:
                        pred_all[j][ia].append(model(inp)["rul"].float().cpu().numpy())
                    finally:
                        handle.remove()
    pos = np.concatenate(pos_all)
    preds = np.stack([np.stack([np.concatenate(chunks) for chunks in comp_preds]) for comp_preds in pred_all])
    return pos, np.concatenate(base_all), preds


def eval_batches(ds, device, width, batch_size=16):
    """(positions in the model file, model input) for the segments of a dataset, in the order and the batch sizes of the extraction."""
    import audit.extract as ex
    from data.datasets import collate_ncmapss
    from models.ncmapss_models import ncmapss_inputs

    for s in range(0, len(ds), batch_size):
        rows = list(range(s, min(s + batch_size, len(ds))))
        inp = ncmapss_inputs(collate_ncmapss([ds[i] for i in rows]), device=device)
        ex.check_inputs(inp, width)
        yield ds.index[rows], inp


def load_rep_file(reps_dir, manifest, model_id=MODEL_ID):
    """The arrays of the representation file of the model, after its SHA-256 has been compared with the manifest."""
    import audit.extract as ex

    path = Path(reps_dir) / f"{model_id}.npz"
    if not path.is_file():
        raise Stop(f"{path} is missing")
    want = ex.read_manifest(manifest).get(path.name)
    got = ex.sha256_file(path)
    if want != got:
        raise Stop(f"{path} differs from the representation manifest")
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files if k != "meta"}, got


def load_fstar_seed0(store, runs_root, device):
    """F*-N seed 0 (best.pt), float32, eval mode, on `device`, with its spec and backend."""
    import audit.extract as ex

    spec = {s.id: s for s in ex.all_specs()}[MODEL_ID]
    y_mean, y_std = ex.y_statistics(store, store.indices("train"))
    backend = ex.backend_of(spec, runs_root)
    model, digest = ex.load_model(spec, y_mean, y_std, runs_root, backend)
    return spec, model.to(device).float().eval(), digest, backend


# ---------------------------------------------------------------------------------------------- records


def pb2_markdown(info):
    L = [
        "# PB2: causal check (R6.2)", "",
        "Written by `python -m audit.causal` (DEC-50 g, DEC-53). RECORD values, F*-N seed 0 only. Nothing here was changed to get a result (R6).", "",
        "For each varying component the theta_tilde probe direction of the health block with the highest EVAL R2 (blocks h1 to h3) is added to that block's output at "
        "every step, alpha * sigma along the direction, alpha in " + ", ".join(f"{a:g}" for a in info["alphas"]) + ". The RUL of every EVAL cycle is predicted again. "
        "Expected sign = sign(corr(theta_j, Y)) on the dev cycles. Slope = RUL cycles per sigma (mean over EVAL cycles). Monotonic = strictly monotonic over the "
        f"{len(info['alphas'])} alphas.", "",
        f"Self-check: alpha = 0 reproduces the RUL of the extraction, largest difference {info['base_check_max_abs']:.2e} RUL cycles (limit {BASE_TOLERANCE}). "
        f"Model: {info['model_id']}, best.pt SHA-256 {info['best_pt_sha256'][:16]}..., backend {info['backend']}, {info['n_eval']} EVAL cycles.", "",
        "| Component | Block | R2 theta_tilde (h1 / h2 / h3, EVAL) | Expected sign | sigma | Slope (RUL per sigma) | Share of cycles with the expected sign of slope | Monotonic, expected sign | Monotonic, opposite sign |",
        "|---|---|---|---|---|---|---|---|---|",
    ]  # fmt: skip
    for c in info["components"]:
        r2 = c["r2_theta_tilde_by_block"]
        s = c["summary"]
        L.append(
            f"| {c['component']} | {c['block']} | {r2['h1']:.3f} / {r2['h2']:.3f} / {r2['h3']:.3f}{' (highest is negative)' if c['highest_r2_is_negative'] else ''} | "
            f"{c['expected_sign']:+d} | {c['sigma']:.4g} | {s['slope_mean']:.4g} | {s['share_slope_expected_sign']:.3f} | {s['monotonic_expected']:.3f} | {s['monotonic_opposite']:.3f} |")  # fmt: skip
    L += ["", "By EVAL unit (unit 14 is outside the dev range of the W summaries on every cycle, AMD-8):", "",
          "| Component | Unit | Cycles | Slope (RUL per sigma) | Monotonic, expected sign | Monotonic, opposite sign |", "|---|---|---|---|---|---|"]  # fmt: skip
    for c in info["components"]:
        for u, s in c["summary"]["by_unit"].items():
            L.append(f"| {c['component']} | {u} | {s['n_cycles']} | {s['slope_mean']:.4g} | {s['monotonic_expected']:.3f} | {s['monotonic_opposite']:.3f} |")
    L += ["", "Mean predicted RUL over the EVAL cycles at each alpha:", "", "| Component | " + " | ".join(f"{a:g}" for a in info["alphas"]) + " |", "|---|" + "---|" * len(info["alphas"])]
    for c in info["components"]:
        L.append(f"| {c['component']} | " + " | ".join(f"{v:.2f}" for v in c["summary"]["mean_rul_by_alpha"]) + " |")
    L += ["", "A direction that the probe can read is not necessarily one the model uses. This check asks whether moving along it moves the RUL, and in which direction.", ""]
    return "\n".join(L)


def _round(obj, nd=6):
    if isinstance(obj, dict):
        return {k: _round(v, nd) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_round(v, nd) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return round(float(obj), nd)
    return obj


# ---------------------------------------------------------------------------------------------- main


def main(argv=None):
    ap = argparse.ArgumentParser(prog="audit.causal")
    ap.add_argument("--plan", default=str(ROOT / "docs" / "results" / PLAN_NAME))
    ap.add_argument("--reps-dir", default=str(ROOT / "runs" / "P6_reps"))
    ap.add_argument("--reps-manifest", default=str(ROOT / "docs" / "results" / "P6_representations.sha256"))
    ap.add_argument("--runs-root", default=str(ROOT / "runs"))
    ap.add_argument("--out-dir", default=str(ROOT / "docs" / "results"))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args(argv)

    t0 = time.time()
    try:
        import torch

        import audit.extract as ex
        from data import ncmapss as nc
        from data.datasets import ncmapss_stats

        plan = load_plan(args.plan)
        reps, rep_sha = load_rep_file(args.reps_dir, args.reps_manifest)
        if plan["rep_sha256"] != rep_sha:
            raise Stop("the plan was made from another representation file than the one in the manifest")
        store = nc.NcmapssStore()
        ex.check_g63_start(store)  # G6.3: also asserts that data.ncmapss_analysis (theta, X_v) is not loaded in this process
        device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
        stats = ncmapss_stats(store)
        spec, model, digest, backend = load_fstar_seed0(store, Path(args.runs_root), device)
        ds = ex.make_datasets(spec, store, stats)["eval"]
        blocks = model.backbone.health_blocks
        if len(blocks) != ex.N_BLOCKS:
            raise Stop(f"expected {ex.N_BLOCKS} health blocks, found {len(blocks)}")
        pos, base, preds = run_steering(model, blocks, eval_batches(ds, device, ex.health_width(spec), args.batch_size), plan, device)
        assert ANALYSIS_MODULE not in sys.modules, "G6.3: data.ncmapss_analysis was loaded during the causal check"
    except (Stop, ImportError, FileNotFoundError, AssertionError, ValueError, KeyError, RuntimeError) as exc:
        print(f"STOP: {exc}")
        return 2

    eval_rows = np.flatnonzero(reps["split"] == EVAL_CODE)
    order = np.argsort(pos)
    if not np.array_equal(pos[order], eval_rows):
        print("STOP: the EVAL cycles of the dataset are not the EVAL cycles of the representation file")
        return 2
    base, preds = base[order], preds[:, :, order]
    unit = reps["unit"][eval_rows]
    diff = float(np.max(np.abs(base - reps["rul"][eval_rows])))
    if diff > BASE_TOLERANCE:
        print(f"STOP: the RUL of this pass differs from the extraction by {diff:.4g} (limit {BASE_TOLERANCE}). The model or its input is not the one that was extracted.")
        return 2

    alphas = [float(a) for a in plan["alphas"]]
    comps = []
    for j, comp in enumerate(plan["components"]):
        s = summarize(alphas, preds[j], comp["expected_sign"], unit)
        comps.append({k: comp[k] for k in ("component", "block", "r2_theta_tilde_by_block", "highest_r2_is_negative", "ridge_alpha", "sigma", "corr_theta_y_dev", "expected_sign")} | {"summary": s})
    info = {
        "model_id": MODEL_ID, "best_pt_sha256": digest, "rep_sha256": rep_sha, "backend": backend, "alphas": alphas, "n_eval": int(eval_rows.size),
        "base_check_max_abs": diff, "components": comps,
    }  # fmt: skip
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "PB2.md").write_text(pb2_markdown(info), encoding="utf-8")
    (out / "PB2.json").write_text(json.dumps(_round(info), indent=1) + "\n", encoding="utf-8")
    print(f"base check: largest |RUL(alpha = 0) - extraction| = {diff:.2e}")
    for c in comps:
        s = c["summary"]
        print(f"{c['component']:14s} block {c['block']}, expected sign {c['expected_sign']:+d}, slope {s['slope_mean']:+.4g} RUL per sigma, monotonic with the expected sign {s['monotonic_expected']:.3f}, opposite {s['monotonic_opposite']:.3f}"
              + ("  (highest R2 of this component is negative)" if c["highest_r2_is_negative"] else ""))
    print(f"\nPB2 done. Records in {out}. {time.time() - t0:.0f} s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
