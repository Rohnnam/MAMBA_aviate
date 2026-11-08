"""P5.13 (PLAN names it scripts/select.py; that name hides the standard module `select`, DEC-38). Rule S (selection) of PLAN P5, from the metrics of the runs. Rule I (inclusion) is added in P5.5.

    python scripts/select_p5.py --stage 1       # prints the table and writes docs/results/P5_stage1_selection.json (stage 2 and 3 the same way)

Rule S: (1) the configuration with the highest VAL AUROC (the best epoch of the run, metrics.json val.auroc). (2) If the difference between the best and the second
configuration is < TIE_MARGIN_AUROC, the one of those two with fewer parameters. (3) If the parameter counts are equal, the first in grid order.
The plan names only "the second configuration", so a third configuration within the margin does not count (DEC-38). Read-only on the runs.
Stage 4 (PLAN P5.5, Rule I): `python scripts/select_p5.py --stage 4` reads the ablation runs (A1, A2, A3 on the DEV folds of train.run_p5.ABLATION_FOLDS) and applies Rule I: SWA is A2
against A1, phase-delta is A3 against A2 (PLAN P5 Rule I item 3). A component is kept if the mean AUROC gain over the folds is >= INCLUDE_MIN_DELTA_AUROC AND the AUROC is higher
with the component in >= INCLUDE_MIN_FOLDS of 4 folds ("higher" is strict: equal is not higher). DEC-44: the ablation has 2 folds, so the second condition is "higher in both folds"
(min_folds_for). It writes docs/results/P5_stage4_ruleI.json. The two-stack partition always stays.
Stage 3 (PLAN P5.3): the two configurations are the mamba1 run of stage 2 and the mamba2 run. A tie goes to mamba1, whatever the parameter counts.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))


def rule_s(rows, tie_margin, tie_prefer=None):
    """rows: list of dicts with id, auroc, n_params, in GRID ORDER. Returns (selected row, reason).
    tie_prefer: the id that wins a tie of the best two, whatever the parameter counts. Stage 3 only: PLAN P5.3 says a tie goes to mamba1."""
    if not rows:
        raise ValueError("no configurations")
    order = {r["id"]: i for i, r in enumerate(rows)}
    ranked = sorted(rows, key=lambda r: (-r["auroc"], order[r["id"]]))
    best = ranked[0]
    if len(ranked) == 1:
        return best, "only one configuration"
    second = ranked[1]
    diff = best["auroc"] - second["auroc"]
    if diff >= tie_margin:
        return best, f"highest VAL AUROC, difference to the second {diff:.4f} >= {tie_margin}"
    if tie_prefer is not None and tie_prefer in (best["id"], second["id"]):
        pick = best if best["id"] == tie_prefer else second
        return pick, f"tie (difference {diff:.4f} < {tie_margin}): the plan says mamba1 (P5.3)"
    if best["n_params"] != second["n_params"]:
        pick = min((best, second), key=lambda r: r["n_params"])
        return pick, f"tie (difference {diff:.4f} < {tie_margin}): fewer parameters"
    pick = min((best, second), key=lambda r: order[r["id"]])
    return pick, f"tie (difference {diff:.4f} < {tie_margin}) and equal parameters: first in grid order"


def rule_i(with_c, without_c, min_delta, min_folds):
    """Rule I for one component. with_c, without_c: VAL AUROC per fold (same order). Returns a dict with the per-fold differences, the mean difference,
    the number of folds with a higher AUROC with the component, and keep (True/False)."""
    if len(with_c) != len(without_c) or not with_c:
        raise ValueError("Rule I needs the same, non-empty list of folds for both sides")
    diffs = [a - b for a, b in zip(with_c, without_c)]
    mean = sum(diffs) / len(diffs)
    higher = sum(d > 0 for d in diffs)
    keep = round(mean, 12) >= min_delta and higher >= min_folds
    return {"diffs": diffs, "mean_diff": mean, "folds_higher": higher, "n_folds": len(diffs), "min_delta": min_delta, "min_folds": min_folds, "keep": keep}


def min_folds_for(n_folds, plan_min_folds):
    """INCLUDE_MIN_FOLDS (3) is for 4 folds. With fewer folds the component must be higher in every fold (DEC-44: 2 folds, higher in both)."""
    return int(plan_min_folds) if n_folds >= 4 else int(n_folds)


def ablation_table(rows, n_folds):
    """rows: the stage 4 rows (stage_rows(4)). Returns {'A1': [auroc per fold], 'A2': [...], 'A3': [...]} in fold order."""
    from models.grid import parse_name

    by = {}
    for r in rows:
        base = parse_name(r["model"])[0]
        by.setdefault({"A1x": "A1", "A2x": "A2", "A3x": "A3"}[base], []).append(r["auroc"])
    if {k: len(v) for k, v in by.items()} != {"A1": n_folds, "A2": n_folds, "A3": n_folds}:
        raise ValueError(f"the ablation needs {n_folds} folds of A1, A2 and A3: {({k: len(v) for k, v in by.items()})}")
    return by


def fstar_from(swa_keep, pd_keep, rows):
    """The F* of Rule I as (name of the existing model or None, text). SWA kept + phase-delta kept = A3; SWA only = A2; neither = A1.
    Phase-delta without SWA has no grid name: P5.6 would need a new model (it is not built before it is needed)."""
    names = {}
    for r in rows:
        from models.grid import parse_name

        names[{"A1x": "A1", "A2x": "A2", "A3x": "A3"}[parse_name(r["model"])[0]]] = r["model"]
    if swa_keep and pd_keep:
        return names["A3"], "A3 (two stacks + SWA + phase-delta)"
    if swa_keep:
        return names["A2"], "A2 (two stacks + SWA)"
    if not pd_keep:
        return names["A1"], "A1 (two stacks only)"
    return None, "two stacks + phase-delta without SWA: this is none of A1, A2, A3, so P5.6 trains it on DEV folds 0-3 and it needs a model name first"


def stage_rows(stage, root):
    from train.run_p5 import run_id, stage_runs

    rows = []
    for r in stage_runs(stage):
        rid = run_id(r["model"], r["lr"], r["kind"], r["fold"], r["seed"])
        p = Path(root) / rid / "metrics.json"
        if not p.is_file():
            raise FileNotFoundError(f"{p} is missing. The run is not complete.")
        m = json.loads(p.read_text(encoding="utf-8"))
        rows.append({"id": rid, "model": r["model"], "lr": r["lr"], "auroc": float((m.get("val") or {})["auroc"]), "n_params": int(m["n_params"]),
                     "best_epoch": m["best_epoch"], "epochs_run": m["epochs_run"], "stop_reason": m["stop_reason"], "hours": m["train_gpu_hours"]})
    return rows


def ablation_main(rows, a):
    import statistics

    from models.registry import load_constants
    from train.run_p5 import ABLATION_FOLDS

    arch = load_constants()["architecture"]
    n = len(ABLATION_FOLDS)
    dmin, fmin = float(arch["INCLUDE_MIN_DELTA_AUROC"]), min_folds_for(n, arch["INCLUDE_MIN_FOLDS"])
    t = ablation_table(rows, n)
    swa = rule_i(t["A2"], t["A1"], dmin, fmin)
    pd = rule_i(t["A3"], t["A2"], dmin, fmin)
    print(f"{'fold':<6}{'A1':>9}{'A2':>9}{'A3':>9}{'A2-A1':>10}{'A3-A2':>10}")
    for i, f in enumerate(ABLATION_FOLDS):
        print(f"{f:<6}{t['A1'][i]:>9.4f}{t['A2'][i]:>9.4f}{t['A3'][i]:>9.4f}{swa['diffs'][i]:>+10.4f}{pd['diffs'][i]:>+10.4f}")
    print(f"{'mean':<6}{statistics.mean(t['A1']):>9.4f}{statistics.mean(t['A2']):>9.4f}{statistics.mean(t['A3']):>9.4f}{swa['mean_diff']:>+10.4f}{pd['mean_diff']:>+10.4f}")
    for name, res in (("SWA (A2 vs A1)", swa), ("phase-delta (A3 vs A2)", pd)):
        print(f"{name}: mean gain {res['mean_diff']:+.4f} (needs >= {dmin}), higher in {res['folds_higher']} of {res['n_folds']} folds (needs >= {fmin}) -> {'KEEP' if res['keep'] else 'REMOVE'}")
    fname, ftext = fstar_from(swa["keep"], pd["keep"], rows)
    print(f"F* = {ftext}" + (f"  [{fname}]" if fname else ""))
    out = Path(a.out or REPO_ROOT / "docs/results/P5_stage4_ruleI.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"stage": "4", "folds": list(ABLATION_FOLDS), "min_delta": dmin, "min_folds": fmin, "auroc": t, "swa": swa, "phase_delta": pd, "fstar_model": fname, "fstar": ftext,
                               "mean": {k: statistics.mean(v) for k, v in t.items()}, "sd": {k: statistics.stdev(v) for k, v in t.items()}, "rows": rows}, indent=2) + "\n", encoding="utf-8")
    print(f"written: {out}")
    return 0


def main(argv=None):
    from models.registry import load_constants

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stage", required=True)
    ap.add_argument("--runs-root", default=str(REPO_ROOT / "runs"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    margin = float(load_constants()["architecture"]["TIE_MARGIN_AUROC"])
    rows = stage_rows(a.stage, a.runs_root)
    if str(a.stage) == "4":
        return ablation_main(rows, a)
    prefer = rows[0]["id"] if str(a.stage) == "3" else None  # stage 3: the first row is the mamba1 run of stage 2 (PLAN P5.3: a tie goes to mamba1)
    sel, why = rule_s(rows, margin, prefer)
    for r in rows:
        print(f"{r['id']:<44} AUROC {r['auroc']:.4f}  params {r['n_params']}  best epoch {r['best_epoch']}  epochs {r['epochs_run']}  {r['hours']:.2f} h  ({r['stop_reason']})")
    print(f"selected: {sel['id']}  ({why})")
    out = Path(a.out or REPO_ROOT / f"docs/results/P5_stage{a.stage}_selection.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"stage": a.stage, "tie_margin": margin, "rows": rows, "selected": sel, "reason": why}, indent=2) + "\n", encoding="utf-8")
    print(f"written: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
