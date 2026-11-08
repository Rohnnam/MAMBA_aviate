#!/usr/bin/env python3
"""P5.14, Table E2: RMSE and NASA score on the EVAL units, F*-N and A0-N, 3 seeds. Reads runs/<run id>/metrics.json and eval_metrics.json.

    python scripts/make_e2.py                      # writes docs/results/E2.md and docs/results/E2.json

Stops (exit 2) if one of the 6 runs is not complete (check G5.1 for the N-CMAPSS runs). It reads results only. It decides nothing.
The sd is over the 3 seeds (n - 1). With 3 seeds it is a rough number.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from train.run_p5n import SEEDS, run_id  # noqa: E402

LABEL = {"fstar": "F*-N", "a0": "A0-N"}


def ms(v):
    v = np.asarray(v, dtype=np.float64)
    return float(v.mean()), (float(v.std(ddof=1)) if v.size > 1 else float("nan"))


def fmt(v, digits=3):
    m, s = ms(v)
    return f"{m:.{digits}f} ± {s:.{digits}f}"


def collect(runs_root, subset="ds02"):
    data, missing = {}, []
    for kind in LABEL:
        data[kind] = []
        for seed in SEEDS:
            d = Path(runs_root) / run_id(kind, seed, subset)
            try:
                m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
                e = json.loads((d / "eval_metrics.json").read_text(encoding="utf-8"))
            except OSError:
                missing.append(d.name)
                continue
            data[kind].append({"seed": seed, "run": d.name, "metrics": m, "eval": e})
    return data, missing


def build(data):
    out = {"models": {}, "paired_f_minus_a0": {}}
    for kind, rows in data.items():
        ev = [r["eval"]["eval"] for r in rows]
        val = [r["metrics"]["val"] for r in rows]
        out["models"][kind] = {
            "label": LABEL[kind], "seeds": [r["seed"] for r in rows],
            "eval_rmse": [x["rmse"] for x in ev], "eval_mae": [x["mae"] for x in ev], "eval_bias": [x["bias"] for x in ev], "eval_nasa_score": [x["nasa_score"] for x in ev],
            "eval_nasa_score_mean": [x["nasa_score_mean"] for x in ev], "val_rmse": [x["rmse"] for x in val],
            "epochs": [r["metrics"]["epochs_run"] for r in rows], "best_epoch": [r["metrics"]["best_epoch"] for r in rows], "n_params": rows[0]["metrics"]["n_params"],
            "gpu_hours": [r["metrics"]["train_gpu_hours"] for r in rows],
            "by_unit_rmse": {u: [r["eval"]["by_unit"][u]["rmse"] for r in rows] for u in rows[0]["eval"]["by_unit"]},
            "unit_fc": {u: rows[0]["eval"]["by_unit"][u]["fc"] for u in rows[0]["eval"]["by_unit"]},
            "rmse_fc_seen": [r["eval"]["fc_seen_in_dev"]["rmse"] for r in rows], "rmse_fc_not_seen": [r["eval"]["fc_not_seen_in_dev"]["rmse"] for r in rows],
            "dev_fc": rows[0]["eval"]["dev_fc"],
        }
    f, a = out["models"]["fstar"], out["models"]["a0"]
    mp = [r["eval"]["mean_predictor"] for r in data["fstar"] + data["a0"]]
    out["mean_predictor"] = {"y_mean_train": mp[0]["y_mean_train"], "eval_rmse": mp[0]["rmse"], "eval_mae": mp[0]["mae"], "eval_bias": mp[0]["bias"], "eval_nasa_score": mp[0]["nasa_score"]}
    if any(abs(x["rmse"] - mp[0]["rmse"]) > 1e-9 for x in mp):
        raise ValueError("the mean-predictor reference differs between runs: the runs do not have the same TRAIN units")
    out["paired_f_minus_a0"] = {k: [x - y for x, y in zip(f[k], a[k])] for k in ("eval_rmse", "eval_nasa_score")}
    return out


def markdown(res):
    f, a = res["models"]["fstar"], res["models"]["a0"]
    L = []
    L.append("# Table E2: N-CMAPSS RUL, EVAL units (PLAN P5.14)\n")
    L.append("Written by `scripts/make_e2.py` from `runs/*/metrics.json` and `runs/*/eval_metrics.json`. Do not edit by hand.\n")
    L.append("Data: DS02. TRAIN units 2, 5, 18, 20; VAL units 10, 16 (early stop on VAL RMSE); EVAL units 11, 14, 15 (the official test units). "
             "Each run is evaluated on the EVAL units once, with the checkpoint of its best VAL epoch (R15). Nothing was selected on EVAL. "
             "Mean ± sd over 3 seeds (sd with n - 1). RMSE is in cycles of RUL. The NASA score is the PHM08 score summed over the EVAL cycles (lower is better; a late prediction costs more).\n")
    L.append("| Model | EVAL RMSE | EVAL MAE | EVAL bias (pred - true) | EVAL NASA score (sum) | VAL RMSE (best epoch) | parameters | epochs run |")
    L.append("|---|---|---|---|---|---|---|---|")
    for m in (f, a):
        L.append(f"| {m['label']} | {fmt(m['eval_rmse'])} | {fmt(m['eval_mae'])} | {fmt(m['eval_bias'])} | {fmt(m['eval_nasa_score'], 1)} | {fmt(m['val_rmse'])} | {m['n_params']} | {fmt(m['epochs'], 1)} |")
    r0 = res["mean_predictor"]
    L.append(f"| reference: predict the TRAIN mean of Y ({r0['y_mean_train']:.1f}) for every cycle, no model | {r0['eval_rmse']:.3f} | {r0['eval_mae']:.3f} | {r0['eval_bias']:.3f} | {r0['eval_nasa_score']:.1f} | - | 0 | - |")
    L.append("\n## Per seed\n")
    L.append("| Seed | F*-N EVAL RMSE | A0-N EVAL RMSE | F*-N minus A0-N | F*-N NASA | A0-N NASA |")
    L.append("|---|---|---|---|---|---|")
    for i, s in enumerate(f["seeds"]):
        L.append(f"| {s} | {f['eval_rmse'][i]:.3f} | {a['eval_rmse'][i]:.3f} | {f['eval_rmse'][i] - a['eval_rmse'][i]:+.3f} | {f['eval_nasa_score'][i]:.1f} | {a['eval_nasa_score'][i]:.1f} |")
    d = res["paired_f_minus_a0"]["eval_rmse"]
    L.append(f"\nMean difference F*-N minus A0-N in EVAL RMSE: {np.mean(d):+.3f} (seed values {', '.join(f'{x:+.3f}' for x in d)}). "
             f"{sum(x < 0 for x in d)} of {len(d)} seeds have F*-N lower. Three seeds do not make a significance test.\n")
    L.append("## EVAL RMSE by unit (mean ± sd over seeds)\n")
    L.append("| Unit | Flight class Fc | Fc in the dev units | F*-N | A0-N |")
    L.append("|---|---|---|---|---|")
    dev_fc = set(f["dev_fc"])
    for u in sorted(f["by_unit_rmse"], key=int):
        L.append(f"| {u} | {f['unit_fc'][u]} | {'yes' if f['unit_fc'][u] in dev_fc else 'no'} | {fmt(f['by_unit_rmse'][u])} | {fmt(a['by_unit_rmse'][u])} |")
    L.append(f"\nThe dev units (TRAIN and VAL) have the flight classes {sorted(dev_fc)}. EVAL units with another class test a condition the models never saw in training. "
             f"EVAL RMSE on the cycles whose Fc is in the dev units: F*-N {fmt(f['rmse_fc_seen'])}, A0-N {fmt(a['rmse_fc_seen'])}. "
             f"On the cycles whose Fc is not in the dev units: F*-N {fmt(f['rmse_fc_not_seen'])}, A0-N {fmt(a['rmse_fc_not_seen'])}.\n")
    L.append("## Notes\n")
    L.append("- The run settings are those of DEC-47: learning rate 1e-3, batch size from `docs/results/P5N_preflight.json`, the NGAFID optimizer and schedule, "
             "MSE loss on the raw Y, output scale fixed from the TRAIN units' Y. No N-CMAPSS tuning was done.")
    L.append("- The EVAL numbers are one draw: 3 seeds, 3 EVAL engines. A difference smaller than the sd over seeds is not a finding.")
    L.append(f"- GPU hours per run (train_gpu_hours): F*-N {fmt(f['gpu_hours'], 2)}, A0-N {fmt(a['gpu_hours'], 2)}.\n")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs-root", default="runs")
    ap.add_argument("--out-dir", default="docs/results")
    ap.add_argument("--subset", default="ds02")
    a = ap.parse_args(argv)
    root = Path(a.runs_root)
    root = root if root.is_absolute() else ROOT / root
    out_dir = Path(a.out_dir)
    out_dir = out_dir if out_dir.is_absolute() else ROOT / out_dir
    data, missing = collect(root, a.subset)
    if missing:
        print("STOP: these runs are not complete (metrics.json and eval_metrics.json): " + ", ".join(missing))
        return 2
    res = build(data)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "E2.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    (out_dir / "E2.md").write_text(markdown(res), encoding="utf-8")
    print(markdown(res))
    print(f"Written: {out_dir / 'E2.md'} and E2.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
