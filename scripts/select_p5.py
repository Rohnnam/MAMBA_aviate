"""P5.13 (PLAN names it scripts/select.py; that name hides the standard module `select`, DEC-38). Rule S (selection) of PLAN P5, from the metrics of the runs. Rule I (inclusion) is added in P5.5.

    python scripts/select_p5.py --stage 1       # prints the table and writes docs/results/P5_stage1_selection.json (stage 2 and 3 the same way)

Rule S: (1) the configuration with the highest VAL AUROC (the best epoch of the run, metrics.json val.auroc). (2) If the difference between the best and the second
configuration is < TIE_MARGIN_AUROC, the one of those two with fewer parameters. (3) If the parameter counts are equal, the first in grid order.
The plan names only "the second configuration", so a third configuration within the margin does not count (DEC-38). Read-only on the runs.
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


def main(argv=None):
    from models.registry import load_constants

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stage", required=True)
    ap.add_argument("--runs-root", default=str(REPO_ROOT / "runs"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    margin = float(load_constants()["architecture"]["TIE_MARGIN_AUROC"])
    if str(a.stage) == "4":
        print("Stage 4 is the ablation (P5.4). Rule S does not apply to it. Rule I (P5.5) is added after the 11 runs are complete.")
        return 2
    rows = stage_rows(a.stage, a.runs_root)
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
