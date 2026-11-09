"""G7.3 and the extraction of R for the seven P7 runs (DEC-56). Package P7B.

    python -m audit.p7_extract                 # G7.3, then the extraction of every run whose file does not exist
    python -m audit.p7_extract --gates-only    # only: are G7.1 and G7.2 on record (docs/results/P7_checks.json) for the files in use?

G7.3: all seven runs of P7 are complete: GRL_l0.01, l0.1, l0.3, l1, l3, F4 (lambda 10) and REGN (regime normalization), all ds02, seed 0. "Complete" is checked from the
files of the run (see run_status). A run that is not complete stops the extraction; the record is written and says which run and why. No run is repeated to improve it.

Extraction (as audit/extract.py of P6B, which is reused, not copied): per run one file runs/P7_reps/<run_id>.npz (not in git) with, for the 648 cycles in the order of the model file,
unit, cycle, fc, split, y, R (the pooled representation = input of the RUL head, 64 values) and rul (the prediction of the model). Eval mode, no gradient, float32, the backend of the run.
The regime run is fed the 18 channels it was trained on (W as before, X_s normalized with the regime normalizer saved in its run folder).
EVAL cycles are read here with eval_ok=True, once per run (R15). The baseline F*-N seed 0 is not extracted again: its file is runs/P6_reps/FstarN_ds02_s0.npz.

G6.3 as in P6B: no model input contains theta or X_v. This module never imports data.ncmapss_analysis (asserted at the start and at the end); the input dict has exactly INPUT_KEYS
with the widths of the model; the 18 channel names are those of the model file. A file that exists is kept only if its best_pt_sha256 is the SHA-256 of the best.pt now in the run folder.
Records: docs/results/P7_runs.json and P7_runs.md (G7.3, training summary, RMSE of each head), docs/results/P7_representations.sha256 (one line per file).
Exit code 0: G7.3 passes and every file exists. 1: G7.3 fails (the record is written). 2: STOP (a file is missing or disagrees).
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import yaml

from audit import erasure, p7_checks, targets
from audit import extract as ex
from data import ncmapss as nc
from data.datasets import ncmapss_stats
from models import p7_models
from models.ncmapss_models import N_XS, learning_rate
from models.p7_models import RegimeDataset
from train.train_ncmapss import y_statistics
from train.train_ngafid import config_from_constants
from utils.runlog import REPO_ROOT

REPS_DIR = "runs/P7_reps"
RUNS_JSON = "P7_runs.json"
STOP_REASONS = ("early_stop", "max_epochs")  # max_steps only comes from --max-steps, which is not a plan run
RUN_FILES = ("config.yaml", "commit.txt", "env.txt", "last.pt", "best.pt", "val_predictions.npz", "metrics.json")
BASELINE_REPS = "runs/P6_reps"
PLAN_BATCH_SIZE = 16
COMPARED_FIT_KEYS = ("lr", "batch_size", "seed", "weight_decay", "warmup_fraction", "grad_clip", "max_epochs", "patience", "precision")


def _abs(p):
    p = Path(p)
    return p if p.is_absolute() else REPO_ROOT / p


# ---------------------------------------------------------------------------------------------- G7.1 and G7.2 on record
def gates_on_record(docs_dir, reps_dir=BASELINE_REPS, store=None):
    """The record of audit.p7_checks says that G7.1 and G7.2 passed, with the baseline file and the W-summary file that are in use now."""
    store = store or nc.NcmapssStore()
    reps = _abs(reps_dir) / f"{p7_checks.BASELINE}.npz"
    wsum = Path(store.cache_dir) / "ds02_p6_wsummaries.npz"
    for p in (reps, wsum):
        if not p.is_file():
            raise targets.InputMismatch(f"{p} is missing")
    return p7_checks.require_gates(_abs(docs_dir) / p7_checks.CHECKS_JSON, targets.sha256_file(reps), targets.sha256_file(wsum))


# ---------------------------------------------------------------------------------------------- G7.3
def plan_fit_config():
    """The fit configuration of a plan run (F*-N, DEC-47; batch size 16; the numbers of configs/plan_constants.yaml and configs/model_fstar.yaml) as a dict."""
    return asdict(config_from_constants(PLAN_BATCH_SIZE, 0, learning_rate("fstar")))


def run_status(run_dir, rid, variant, lam, expected_params, plan_cfg=None):
    """Is the run complete? Returns {"id", "complete", "problems", and the numbers of the run}."""
    plan_cfg = plan_cfg or plan_fit_config()
    run_dir = Path(run_dir)
    problems = []
    out = {"id": rid, "variant": variant, "lambda": lam, "complete": False, "problems": problems}
    if not run_dir.is_dir():
        problems.append("the run folder does not exist")
        return out
    for f in RUN_FILES + (("regime_normalizer.npz",) if variant == "regime" else ()):
        if not (run_dir / f).is_file():
            problems.append(f"{f} is missing")
    for f in ("eval_metrics.json", "eval_predictions.npz"):
        if (run_dir / f).exists():
            problems.append(f"{f} exists: the EVAL units were read by the training run (R15)")
    if (run_dir / "metrics.json").is_file() and (run_dir / "config.yaml").is_file():
        m = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        cfg = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
        val = m.get("val") or {}
        rmse = val.get("rmse")
        out.update(
            epochs_run=m.get("epochs_run"), best_epoch=m.get("best_epoch"), stop_reason=m.get("stop_reason"), val_rmse=rmse, n_params=m.get("n_params"),
            train_gpu_hours=m.get("train_gpu_hours"), peak_gpu_mb=m.get("peak_gpu_mb"), val_adv_loss=(m.get("grl") or {}).get("val_adv_loss_at_best_epoch"),
        )
        if m.get("stop_reason") not in STOP_REASONS:
            problems.append(f"stop_reason is {m.get('stop_reason')!r}")
        if not (isinstance(m.get("epochs_run"), int) and m["epochs_run"] >= 1 and isinstance(m.get("best_epoch"), int) and 1 <= m["best_epoch"] <= m["epochs_run"]):
            problems.append("epochs_run or best_epoch is not valid")
        if not (isinstance(rmse, (int, float)) and np.isfinite(rmse)):
            problems.append(f"the best VAL RMSE is {rmse!r}")
        if m.get("n_params") != expected_params or cfg.get("n_params") != expected_params:
            problems.append(f"n_params is {m.get('n_params')} / {cfg.get('n_params')}, expected {expected_params}")
        if cfg.get("decision") != "DEC-55":
            problems.append(f"config.yaml decision is {cfg.get('decision')!r}, expected 'DEC-55'")
        if (cfg.get("limits") or {}).get("train") or (cfg.get("limits") or {}).get("val"):
            problems.append("the run used --limit-train or --limit-val (a smoke test), not a full run")
        fit = cfg.get("fit_config") or {}
        for k in COMPARED_FIT_KEYS:
            if fit.get(k) != plan_cfg.get(k):
                problems.append(f"fit_config {k} is {fit.get(k)!r}, the plan run has {plan_cfg.get(k)!r}")
        if fit.get("max_steps") is not None:
            problems.append(f"fit_config max_steps is {fit.get('max_steps')!r}")
        if variant in ("grl", "f4"):
            g = cfg.get("grl") or {}
            if g.get("lambda") is None or abs(float(g["lambda"]) - float(lam)) > 1e-12 * max(1.0, abs(float(lam))):
                problems.append(f"the lambda of the run is {g.get('lambda')}, expected {lam}")
            if (m.get("grl") or {}).get("lambda") is None or abs(float(m["grl"]["lambda"]) - float(lam)) > 1e-12 * max(1.0, abs(float(lam))):
                problems.append("metrics.json has another lambda than the plan")
        elif cfg.get("grl"):
            problems.append("the regime run has a GRL block")
        if variant == "regime":
            r = cfg.get("regime") or {}
            if r.get("k") != erasure.constants()["REGIME_KMEANS"]:
                problems.append(f"the regime run has k = {r.get('k')}")
        if cfg.get("seed") != 0 or str(cfg.get("subset")).lower() != "ds02":
            problems.append("the run is not ds02 seed 0")
    out["complete"] = not problems
    return out


def check_g73(runs_root, expected_params=None, plan_cfg=None):
    """G7.3: the seven planned runs are complete. Returns {"pass", "runs": [...]}."""
    exp = p7_models.EXPECTED_PARAMS if expected_params is None else expected_params
    plan_cfg = plan_cfg or plan_fit_config()
    rows = [run_status(Path(runs_root) / rid, rid, variant, lam, exp, plan_cfg) for rid, variant, lam in p7_models.planned_runs()]
    return {"pass": bool(all(r["complete"] for r in rows)) and len(rows) == 7, "n_planned": len(rows), "n_complete": sum(r["complete"] for r in rows), "runs": rows}


# ---------------------------------------------------------------------------------------------- extraction
def datasets_of(variant, store, stats, run_dir):
    if variant == "regime":
        norm = erasure.RegimeNormalizer.load(Path(run_dir) / "regime_normalizer.npz")
        return {s: RegimeDataset(store, s, stats["mean"], stats["std"], norm, eval_ok=(s == "eval")) for s in ex.SPLITS}, norm
    return ex.make_datasets(ex.Spec("p7", "fstar", None), store, stats), None


def extract_run(rid, variant, lam, store, stats, runs_root, reps_dir, device, batch_size, backend_arg, y_mean, y_std, g63):
    """Write runs/P7_reps/<rid>.npz. Returns the meta dict."""
    run_dir = Path(runs_root) / rid
    spec = ex.Spec(rid, "fstar", rid)
    backend = ex.backend_of(spec, runs_root) if backend_arg == "from-run" else backend_arg
    model, digest = ex.load_model(spec, y_mean, y_std, runs_root, backend)
    ex.check_model_widths(model, N_XS)
    ds, norm = datasets_of(variant, store, stats, run_dir)
    arrays = ex.extract_arrays(model, [], ds, store.n_segments, device, N_XS, batch_size)
    assert set(arrays) == {"R", "rul"}, "only the tap R is extracted in P7"
    head_err = ex.pooled_check(model, arrays)
    diff = ex.saved_prediction_difference(store, arrays["rul"], run_dir)
    meta = {
        "model_id": rid, "kind": "fstar", "variant": variant, "label": p7_models.LABEL[variant], "lambda": lam, "run": rid, "best_pt_sha256": digest,
        "n_params": int(model.n_params), "backend": backend, "d_model": int(model.d_model), "taps": ["R"], "precision": "float32, eval, no gradient",
        "torch": torch.__version__, "device": str(device), "batch_size": int(batch_size), "head_check_max_abs": head_err, "saved_diff": diff,
        "rmse": ex.rmse_by_split(store, arrays["rul"]), "g63": g63, "n_segments": int(store.n_segments), "y_mean": y_mean, "y_std": y_std,
        "regime_counts": None if norm is None else norm.counts.tolist(),
    }
    ex.save_model_file(Path(reps_dir) / f"{rid}.npz", store, arrays, meta)
    return meta


def file_matches_weights(path, runs_root, rid):
    """An existing file is kept only if it was made from the best.pt that is in the run folder now."""
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    return meta.get("best_pt_sha256") == ex.sha256_file(Path(runs_root) / rid / "best.pt"), meta


# ---------------------------------------------------------------------------------------------- records
def _fmt(v, nd=4):
    return "n/a" if v is None else (f"{v:.{nd}g}" if isinstance(v, float) else str(v))


def markdown(rec):
    g = rec["g73"]
    lines = [
        "# P7 runs: G7.3 and extraction (P7.2, P7.3, P7.5)", "",
        "Written by `audit/p7_extract.py` (DEC-56). RECORD values and one gate. Nothing here is a result of P7: no probe, no CR, no CE.", "",
        f"G7.3 (all seven runs complete): **{'PASS' if g['pass'] else 'FAIL'}** ({g['n_complete']} of {g['n_planned']}).", "",
        "| Run | Variant | lambda | Complete | Epochs | Best epoch | Stop | Best VAL RMSE (training pass) | VAL adversary loss at best | GPU hours | Problems |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in g["runs"]:
        lines.append(f"| {r['id']} | {r['variant']} | {_fmt(r['lambda'])} | {'yes' if r['complete'] else 'NO'} | {_fmt(r.get('epochs_run'))} | {_fmt(r.get('best_epoch'))} | "
                     f"{_fmt(r.get('stop_reason'))} | {_fmt(r.get('val_rmse'))} | {_fmt(r.get('val_adv_loss'))} | {_fmt(r.get('train_gpu_hours'))} | {'; '.join(r['problems']) or '-'} |")
    ext = rec.get("extraction") or []
    if ext:
        lines += ["", "Extraction (float32, eval mode, the backend of the run; EVAL cycles read once per run, R15). RMSE of the own head of each run, in RUL cycles. "
                  "The baseline F*-N seed 0 (not extracted again, P6B) had RMSE 8.136 / 8.177 / 10.69 on TRAIN / VAL / EVAL.", "",
                  "| Run | Params | Backend | Own-head RMSE TRAIN | VAL | EVAL | max abs diff vs saved VAL predictions (bf16) | head check | best.pt SHA-256 |", "|---|---|---|---|---|---|---|---|---|"]
        for m in ext:
            d = (m.get("saved_diff") or {}).get("val")
            lines.append(f"| {m['model_id']} | {m['n_params']} | {m['backend']} | {m['rmse']['train']:.4g} | {m['rmse']['val']:.4g} | {m['rmse']['eval']:.4g} | {_fmt(d)} | "
                         f"{m['head_check_max_abs']:.2e} | `{(m['best_pt_sha256'] or '')[:16]}...` |")
        reg = [m for m in ext if m.get("regime_counts")]
        for m in reg:
            lines += ["", f"Regime normalization ({m['model_id']}): dev steps per regime {m['regime_counts']}."]
    lines += ["", f"Gates on record when this was run: G7.1 {'PASS' if rec['gates']['g71']['pass'] else 'FAIL'}, G7.2 {'PASS' if rec['gates']['g72']['pass'] else 'FAIL'} "
              "(docs/results/P7_checks.json).", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------- command line
def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--gates-only", action="store_true", help="only check that G7.1 and G7.2 are on record for the files in use")
    ap.add_argument("--runs-root", default="runs")
    ap.add_argument("--reps-dir", default=REPS_DIR)
    ap.add_argument("--docs-dir", default="docs/results")
    ap.add_argument("--baseline-reps-dir", default=BASELINE_REPS)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--backend", default="from-run", choices=["from-run", "ref", "fused"])
    return ap


def main(argv=None, store=None, stats=None):
    args = build_parser().parse_args(argv)
    docs_dir = _abs(args.docs_dir)
    try:
        erasure.constants()
        store = store or nc.NcmapssStore()
        gates = gates_on_record(args.docs_dir, args.baseline_reps_dir, store)
        if args.gates_only:
            print("G7.1 and G7.2 are on record as passed, with the baseline file and the W-summary file that are in use.")
            return 0
        g63 = ex.check_g63_start(store)
    except (targets.InputMismatch, FileNotFoundError, ValueError, AssertionError, ModuleNotFoundError) as e:
        print(f"STOP: {e}")
        return 2
    runs_root, reps_dir = _abs(args.runs_root), _abs(args.reps_dir)
    g73 = check_g73(runs_root)
    rec = {"g73": g73, "gates": {"g71": {"pass": gates["g71"]["pass"]}, "g72": {"pass": gates["g72"]["pass"]}}, "extraction": [], "note": "No probe, no CR, no CE is computed here."}
    docs_dir.mkdir(parents=True, exist_ok=True)

    def write_record():
        (docs_dir / RUNS_JSON).write_text(json.dumps(p7_checks.round_floats(rec), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        (docs_dir / "P7_runs.md").write_text(markdown(rec), encoding="utf-8")

    for r in g73["runs"]:
        print(f"{r['id']}: {'complete' if r['complete'] else 'NOT complete: ' + '; '.join(r['problems'])}")
    if not g73["pass"]:
        write_record()
        print(f"G7.3 FAIL: {g73['n_complete']} of {g73['n_planned']} runs are complete. Nothing is extracted. The record is docs/results/{RUNS_JSON}.")
        return 1
    try:
        stats = stats or ncmapss_stats(store)
        device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
        y_mean, y_std = y_statistics(store, store.indices("train"))
        for rid, variant, lam in p7_models.planned_runs():
            path = reps_dir / f"{rid}.npz"
            if path.exists():
                same, meta = file_matches_weights(path, runs_root, rid)
                if not same:
                    print(f"STOP: {path} was extracted from other weights than the best.pt in {runs_root / rid}. I do not replace it. Remove it by hand if that is intended.")
                    return 2
                print(f"{rid}: file exists and matches best.pt, kept (no re-extraction).")
                rec["extraction"].append(meta)
                continue
            meta = extract_run(rid, variant, lam, store, stats, runs_root, reps_dir, device, args.batch_size, args.backend, y_mean, y_std, g63)
            rec["extraction"].append(meta)
            print(f"{rid}: {path.name} written. params {meta['n_params']}, RMSE train/val/eval {meta['rmse']['train']:.4g}/{meta['rmse']['val']:.4g}/{meta['rmse']['eval']:.4g}, "
                  f"head check {meta['head_check_max_abs']:.2e}, saved diff {meta['saved_diff']}")
        assert ex.ANALYSIS_MODULE not in sys.modules, "G6.3: data.ncmapss_analysis was loaded during the extraction"
    except (targets.InputMismatch, FileNotFoundError, ValueError, AssertionError, RuntimeError, KeyError) as e:
        write_record()
        print(f"STOP: {e}")
        return 2
    write_record()
    ids = [rid for rid, _, _ in p7_models.planned_runs()]
    lines = [f"{ex.sha256_file(reps_dir / f'{rid}.npz')}  {Path(args.reps_dir).as_posix()}/{rid}.npz" for rid in ids]
    (docs_dir / "P7_representations.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"G7.3 PASS: 7 of 7 runs complete. G6.3 PASS: no theta or X_v in any model input; the analysis module was never loaded. 7 files in {args.reps_dir}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
