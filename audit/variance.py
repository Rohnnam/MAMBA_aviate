"""P6.12 (R6.3). Within-flight and between-flight variance of the last health block of F*-N seed 0 on the EVAL flights. PLAN P6, DEC-50 (h), DEC-53.

    python -m audit.variance

h = the output of health block 4 at each step (the 10-to-1 block mean of the model file is already in the steps), 64 dimensions. For the EVAL flights (one
flight = one cycle): total variance = within + between, in each dimension, then summed over the dimensions.
    within   = the step-weighted mean of the variance inside each flight
    between  = the step-weighted variance of the flight means
Both are reported as fractions of the total (they add to 1). Also per EVAL unit.

Self-check (STOP above 1e-3 of the scale): the mean of the valid steps of each flight, computed here from the per-step outputs, equals the pooled h4 of the
representation file. This checks that the valid steps are the ones the extraction pooled. The process never loads theta (G6.3).
Exit code 0: done. 2: STOP.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from audit.causal import ANALYSIS_MODULE, EVAL_CODE, MODEL_ID, Stop, eval_batches, load_fstar_seed0, load_rep_file

ROOT = Path(__file__).resolve().parents[1]
MEAN_TOLERANCE = 1e-3  # relative to the largest |h4| of the representation file


# ---------------------------------------------------------------------------------------------- numpy part


def decompose(counts, means, variances):
    """counts: (C,) steps per flight. means, variances: (C, d) mean and variance (divisor n) of the steps of each flight.

    Returns within, between and total per dimension, their sums, and the two fractions of the total (law of total variance: total = within + between)."""
    n = np.asarray(counts, dtype=np.float64)
    m = np.asarray(means, dtype=np.float64)
    v = np.asarray(variances, dtype=np.float64)
    if n.ndim != 1 or m.shape != v.shape or m.shape[0] != n.shape[0] or np.any(n < 1):
        raise ValueError("counts (C,), means and variances (C, d), at least one step in each flight")
    total_steps = n.sum()
    grand = (n[:, None] * m).sum(axis=0) / total_steps
    within = (n[:, None] * v).sum(axis=0) / total_steps
    between = (n[:, None] * (m - grand) ** 2).sum(axis=0) / total_steps
    total = within + between
    s = float(total.sum())
    if s <= 0:
        raise ValueError("the total variance is zero")
    return {
        "n_flights": int(n.shape[0]), "n_steps": int(total_steps), "d": int(m.shape[1]),
        "within_sum": float(within.sum()), "between_sum": float(between.sum()), "total_sum": s,
        "within_fraction": float(within.sum() / s), "between_fraction": float(between.sum() / s),
    }  # fmt: skip


# ---------------------------------------------------------------------------------------------- torch part


def collect_block_stats(model, block, batches):
    """Per flight: the number of valid steps, the mean and the variance (divisor n) of the block output over them. float64.

    Returns (positions (n,), counts (n,), means (n, d), variances (n, d))."""
    import torch

    kept = {}

    def capture(_module, _args, output):
        kept["h"] = (output[0] if isinstance(output, (tuple, list)) else output).detach()

    pos_all, counts, means, variances = [], [], [], []
    model.eval()
    handle = block.register_forward_hook(capture)
    try:
        with torch.no_grad():
            for pos, inp in batches:
                model(inp)
                h = kept["h"].double()
                valid = inp["length_mask"].bool()
                for b in range(h.shape[0]):
                    x = h[b][valid[b]]
                    counts.append(int(x.shape[0]))
                    means.append(x.mean(dim=0).cpu().numpy())
                    variances.append(x.var(dim=0, unbiased=False).cpu().numpy())
                pos_all.append(np.asarray(pos))
    finally:
        handle.remove()
    return np.concatenate(pos_all), np.array(counts), np.stack(means), np.stack(variances)


# ---------------------------------------------------------------------------------------------- records


def pb3_markdown(info):
    a = info["all"]
    L = [
        "# PB3: within-flight and between-flight variance (R6.3)", "",
        "Written by `python -m audit.variance` (DEC-50 h, DEC-53). RECORD values, F*-N seed 0, output of health block 4 at each step, EVAL flights. "
        "One flight = one cycle. Total variance = mean within-flight variance + variance of the flight means, per dimension, summed over the "
        f"{a['d']} dimensions. Both parts are step-weighted.", "",
        f"Self-check: the mean of the valid steps equals the pooled h4 of the representation file, largest difference {info['mean_check_max_abs']:.2e} "
        f"(relative to the scale {info['mean_check_scale']:.3g}).", "",
        "| EVAL rows | Flights | Steps | Within-flight fraction | Between-flight fraction | Total variance (sum over dimensions) |", "|---|---|---|---|---|---|",
        f"| all EVAL flights | {a['n_flights']} | {a['n_steps']} | {a['within_fraction']:.4f} | {a['between_fraction']:.4f} | {a['total_sum']:.4g} |",
    ]  # fmt: skip
    for u, s in info["by_unit"].items():
        L.append(f"| unit {u} | {s['n_flights']} | {s['n_steps']} | {s['within_fraction']:.4f} | {s['between_fraction']:.4f} | {s['total_sum']:.4g} |")
    L += ["", "The per-unit rows use the variance around each unit's own mean of the flight means. The first row is the record the PLAN asks for.", ""]
    return "\n".join(L)


def _round(obj, nd=6):
    if isinstance(obj, dict):
        return {k: _round(v, nd) for k, v in obj.items()}
    if isinstance(obj, (float, np.floating)):
        return round(float(obj), nd)
    return obj


def main(argv=None):
    ap = argparse.ArgumentParser(prog="audit.variance")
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

        reps, rep_sha = load_rep_file(args.reps_dir, args.reps_manifest)
        store = nc.NcmapssStore()
        ex.check_g63_start(store)
        device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
        stats = ncmapss_stats(store)
        spec, model, digest, backend = load_fstar_seed0(store, Path(args.runs_root), device)
        ds = ex.make_datasets(spec, store, stats)["eval"]
        blocks = model.backbone.health_blocks
        if len(blocks) != ex.N_BLOCKS:
            raise Stop(f"expected {ex.N_BLOCKS} health blocks, found {len(blocks)}")
        pos, counts, means, variances = collect_block_stats(model, blocks[-1], eval_batches(ds, device, ex.health_width(spec), args.batch_size))
        assert ANALYSIS_MODULE not in sys.modules, "G6.3: data.ncmapss_analysis was loaded during the variance split"
    except (Stop, ImportError, FileNotFoundError, AssertionError, ValueError, KeyError, RuntimeError) as exc:
        print(f"STOP: {exc}")
        return 2

    eval_rows = np.flatnonzero(reps["split"] == EVAL_CODE)
    order = np.argsort(pos)
    if not np.array_equal(pos[order], eval_rows):
        print("STOP: the EVAL cycles of the dataset are not the EVAL cycles of the representation file")
        return 2
    counts, means, variances = counts[order], means[order], variances[order]
    h4 = np.asarray(reps["h4"], dtype=np.float64)[eval_rows]
    scale = float(np.abs(h4).max())
    diff = float(np.max(np.abs(means - h4)))
    if diff > MEAN_TOLERANCE * max(scale, 1.0):
        print(f"STOP: the mean of the valid steps differs from the pooled h4 of the extraction by {diff:.4g} (scale {scale:.4g}). The valid steps are not the pooled ones.")
        return 2
    unit = reps["unit"][eval_rows]
    info = {
        "model_id": MODEL_ID, "best_pt_sha256": digest, "rep_sha256": rep_sha, "backend": backend, "mean_check_max_abs": diff, "mean_check_scale": scale,
        "all": decompose(counts, means, variances),
        "by_unit": {int(u): decompose(counts[unit == u], means[unit == u], variances[unit == u]) for u in sorted(set(unit.tolist()))},
    }  # fmt: skip
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "PB3.md").write_text(pb3_markdown(info), encoding="utf-8")
    (out / "PB3.json").write_text(json.dumps(_round(info), indent=1) + "\n", encoding="utf-8")
    a = info["all"]
    print(f"mean check: largest |mean of valid steps - pooled h4| = {diff:.2e} (scale {scale:.3g})")
    print(f"EVAL flights {a['n_flights']}, steps {a['n_steps']}: within-flight fraction {a['within_fraction']:.4f}, between-flight fraction {a['between_fraction']:.4f}")
    for u, s in info["by_unit"].items():
        print(f"  unit {u}: within {s['within_fraction']:.4f}, between {s['between_fraction']:.4f} ({s['n_flights']} flights)")
    print(f"\nPB3 done. Records in {out}. {time.time() - t0:.0f} s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
