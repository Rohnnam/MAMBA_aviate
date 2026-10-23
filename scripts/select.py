"""P5.13. Rule S (selection) of PLAN P5, from the metrics of the runs. Rule I (inclusion) is added in P5.5.

    python scripts/select.py --stage 1       # prints the table and writes docs/results/P5_stage1_selection.json

Rule S: (1) the configuration with the highest VAL AUROC (the best epoch of the run, metrics.json val.auroc). (2) If the difference between the best and the second
configuration is < TIE_MARGIN_AUROC, the one of those two with fewer parameters. (3) If the parameter counts are equal, the first in grid order.
The plan names only "the second configuration", so a third configuration within the margin does not count (DEC-38). Read-only on the runs.
"""
from __future__ import annotations

import sys
from pathlib import Path

# The name of this file (PLAN P5.13) is also the name of a standard module. Run as a script, this folder is first on sys.path and would hide it.
# Take the folder out before anything else is imported.
_HERE = Path(__file__).resolve().parent
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != _HERE]

import argparse  # noqa: E402
import json  # noqa: E402

REPO_ROOT = _HERE.parent
sys.path.insert(0, str(REPO_ROOT))


def rule_s(rows, tie_margin):
    """rows: list of dicts with id, auroc, n_params, in GRID ORDER. Returns (selected row, reason)."""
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
    rows = stage_rows(a.stage, a.runs_root)
    sel, why = rule_s(rows, margin)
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
