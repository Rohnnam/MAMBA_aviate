"""P5 checks G5.1 to G5.4 (PLAN P5). New file. It reads results and runs the stream check on trained weights. It decides nothing and changes no run.

    python -m train.p5_checks            # writes docs/results/P5_checks.json, exit 0 if all four GATE checks pass, exit 3 if one fails

G5.1  All planned runs are complete. "Planned" is the count of PLAN Section 8 as changed by DEC-43 to DEC-46. The list is made from the launcher code
      (train/run_p5.py stage_runs 1 to 6, train/run_p5n.py run_list) and not typed again here:
        NGAFID, P5: stages 1 to 3 (8 runs), the A2 run of fold 0 that decided SWA (1), stage 4 (A1 and A1p on folds 0 and 1, 4), stage 5 (F* seed 0, folds 2 and 3, 2),
        stage 6 (F* seeds 1 and 2, fold 0, 2) = 17.   NGAFID, P3, needed by Table E1: A0 on DEV folds 0 to 3 = 4.   N-CMAPSS: F*-N and A0-N, seeds 0 to 2 = 6.
      A NGAFID run is complete when metrics.json exists. An N-CMAPSS run is complete when metrics.json and eval_metrics.json exist.
G5.2  scripts/select_p5.py (the script of PLAN P5.13, named select_p5 by DEC-38) is run again on the run metrics, stages 1 to 4. Its output must equal the saved output
      in docs/results and the selection and inclusion records of docs/decisions.md (DEC-39, DEC-40, DEC-42, DEC-46), and configs/model_fstar.yaml must name the F* of Rule I.
G5.3  F* with trained weights passes G4E.1 (stream R equals parallel R, relative error <= TOL_REL_EQUIV, fp32) on 10 DEV flights. The weights are runs/<F* run>/best.pt of
      DEV fold 0, seed 0. The flights are 10 flights of the TRAIN part of DEV fold 0 (numpy default_rng(0), as in P4E). HOLDOUT is never read (R14). The check function is
      train.p4_checks.check_g4e1 (locked); it is called, not copied.
G5.4  N-CMAPSS inputs do not contain theta or X_v. Every one of the six runs saved the check in config.yaml at its start. Here it is made again on the real model file, and
      on a real batch of TRAIN segments the input dict of models.ncmapss_models.ncmapss_inputs must have exactly the allowed keys and the widths 4 (W) and 14 (X_s).
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import yaml

from utils.runlog import REPO_ROOT

EXPECTED = {"ngafid_p5": 17, "a0_dev": 4, "ncmapss": 6}
# Which record of docs/decisions.md holds the result of which stage of scripts/select_p5.py.
DECISION_OF_STAGE = {"1": "DEC-39", "2": "DEC-40", "3": "DEC-42", "4": "DEC-46"}
OUT = "docs/results/P5_checks.json"
G53_FLIGHTS = 10


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------------------------- G5.1
def planned_runs(repo_root=None):
    """{'ngafid_p5': [run ids], 'a0_dev': [...], 'ncmapss': [...]}. Unique ids, in launch order."""
    from models.grid import grid_name, parse_name
    from train import run_p5n as rp
    from train.run_p5 import FOLD, KIND, SEED, run_id, selected_run, stage_runs

    root = Path(repo_root or REPO_ROOT)
    ngafid = []
    for stage in (1, 2, 3, 4, 5, 6):
        for r in stage_runs(stage, root):
            rid = run_id(r["model"], r["lr"], r["kind"], r["fold"], r["seed"])
            if rid not in ngafid:
                ngafid.append(rid)
    model, lr = selected_run(3, root)
    _, d, w, ssm = parse_name(model)
    a2 = run_id(grid_name("A2x", d, w, ssm), lr, KIND, FOLD, SEED)  # the A2 run on fold 0 that decided SWA (DEC-45, DEC-46)
    if a2 not in ngafid:
        ngafid.append(a2)
    return {"ngafid_p5": ngafid, "a0_dev": [f"A0_dev{k}_s0" for k in range(4)], "ncmapss": [rp.run_id(r["kind"], r["seed"]) for r in rp.run_list()]}


def check_g51(runs_root, repo_root=None):
    from train import run_p5n as rp
    from train.run_p5 import run_state

    plan = planned_runs(repo_root)
    counts = {k: len(v) for k, v in plan.items()}
    missing = []
    for k, ids in plan.items():
        for rid in ids:
            state = rp.run_state(runs_root, rid) if k == "ncmapss" else run_state(runs_root, rid)
            if state != "complete":
                missing.append(f"{rid} ({state})")
    ok = counts == EXPECTED and not missing
    return {"pass": bool(ok), "expected_counts": EXPECTED, "counts": counts, "n_complete": sum(counts.values()) - len(missing), "n_planned": sum(counts.values()),
            "missing": missing, "run_ids": plan, "rule": "17 NGAFID P5 runs (DEC-44, DEC-45, DEC-46) + 4 A0 DEV runs (P3) + 6 N-CMAPSS runs (DEC-47), each complete"}


# ---------------------------------------------------------------------------------------------- G5.2
def _load_select_p5(repo_root):
    path = Path(repo_root) / "scripts" / "select_p5.py"
    spec = importlib.util.spec_from_file_location("select_p5_g52", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def decision_section(text, dec):
    """The text of one record of docs/decisions.md (from its '## DEC-nn' line to the next '## ')."""
    m = re.search(rf"^## {re.escape(dec)}\s*$(.*?)(?=^## |\Z)", text, re.S | re.M)
    if not m:
        raise KeyError(f"{dec} is not in docs/decisions.md")
    return m.group(1)


def result_text(section):
    m = re.search(r"^Result:(.*?)(?=^[A-Z][A-Za-z ]*:|\Z)", section, re.S | re.M)
    if not m:
        raise KeyError("the record has no 'Result:' line")
    return m.group(1)


def decision_selected(section):
    m = re.search(r"selected\s+([A-Za-z0-9_.\-]+_s\d+)", result_text(section))
    if not m:
        raise KeyError("no 'selected <run id>' in the Result of the record")
    return m.group(1)


def decision_rule_i(section):
    res = result_text(section)
    out = {}
    for key, label in (("swa", "SWA"), ("phase_delta", "Phase-delta")):
        m = re.search(rf"{label}:([^\n]*?)->\s*(KEEP|REMOVE)", res)
        if not m:
            raise KeyError(f"no '{label}: ... -> KEEP|REMOVE' in the Result of the record")
        g = re.search(r"mean gain\s*([+-]?\d+\.\d+)", m.group(1))
        out[key] = {"keep": m.group(2) == "KEEP", "mean_gain": float(g.group(1)) if g else None}
    f = re.search(r"F\*\s*=\s*([A-Za-z0-9_]+)", res)
    if not f:
        raise KeyError("no 'F* = <model>' in the Result of the record")
    out["fstar_model"] = f.group(1)
    return out


def _run_select(sel, stage, runs_root, tmp):
    out = Path(tmp) / f"stage{stage}.json"
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = sel.main(["--stage", str(stage), "--runs-root", str(runs_root), "--out", str(out)])
    if code != 0:
        raise RuntimeError(f"select_p5.py --stage {stage} returned {code}")
    return json.loads(out.read_text(encoding="utf-8")), buf.getvalue()


def check_g52(runs_root, repo_root=None):
    root = Path(repo_root or REPO_ROOT)
    sel = _load_select_p5(root)
    dtext = (root / "docs" / "decisions.md").read_text(encoding="utf-8")
    stages, problems = {}, []
    with tempfile.TemporaryDirectory() as tmp:
        for stage in ("1", "2", "3", "4"):
            dec = DECISION_OF_STAGE[stage]
            fresh, _ = _run_select(sel, stage, runs_root, tmp)
            saved_path = root / "docs" / "results" / ("P5_stage4_ruleI.json" if stage == "4" else f"P5_stage{stage}_selection.json")
            saved = json.loads(saved_path.read_text(encoding="utf-8"))
            section = decision_section(dtext, dec)
            if stage != "4":
                want = decision_selected(section)
                row = {"stage": stage, "record": dec, "selected_now": fresh["selected"]["id"], "selected_saved": saved["selected"]["id"], "selected_in_record": want,
                       "rows_equal_saved": fresh["rows"] == saved["rows"], "reason_now": fresh["reason"]}
                row["pass"] = bool(row["selected_now"] == row["selected_saved"] == want and row["rows_equal_saved"])
            else:
                want = decision_rule_i(section)
                row = {"stage": stage, "record": dec,
                       "swa_keep_now": fresh["swa"]["keep"], "swa_keep_saved": saved["swa"]["keep"], "swa_keep_in_record": want["swa"]["keep"],
                       "phase_delta_keep_now": fresh["phase_delta"]["keep"], "phase_delta_keep_saved": saved["phase_delta"]["keep"], "phase_delta_keep_in_record": want["phase_delta"]["keep"],
                       "fstar_now": fresh["fstar_model"], "fstar_saved": saved["fstar_model"], "fstar_in_record": want["fstar_model"],
                       "mean_gain_now": {"swa": fresh["swa"]["mean_diff"], "phase_delta": fresh["phase_delta"]["mean_diff"]},
                       "mean_gain_in_record": {"swa": want["swa"]["mean_gain"], "phase_delta": want["phase_delta"]["mean_gain"]},
                       "auroc_equal_saved": fresh["auroc"] == saved["auroc"] and fresh["auroc_other"] == saved["auroc_other"]}
                gains_ok = all(want[k]["mean_gain"] is not None and abs(round(fresh[k]["mean_diff"], 4) - want[k]["mean_gain"]) < 1e-9 for k in ("swa", "phase_delta"))
                row["gains_equal_record_at_4_decimals"] = bool(gains_ok)
                row["pass"] = bool(row["swa_keep_now"] == row["swa_keep_saved"] == row["swa_keep_in_record"]
                                   and row["phase_delta_keep_now"] == row["phase_delta_keep_saved"] == row["phase_delta_keep_in_record"]
                                   and row["fstar_now"] == row["fstar_saved"] == row["fstar_in_record"] and gains_ok and row["auroc_equal_saved"])
            if not row["pass"]:
                problems.append(f"stage {stage} ({dec})")
            stages[stage] = row
    cfgp = root / "configs" / "model_fstar.yaml"
    cfg = yaml.safe_load(cfgp.read_text(encoding="utf-8"))
    cfg_ok = cfg.get("model") == stages["4"]["fstar_now"]
    if not cfg_ok:
        problems.append("configs/model_fstar.yaml")
    return {"pass": bool(not problems), "stages": stages, "fstar_yaml_model": cfg.get("model"), "fstar_yaml_equals_rule_i": bool(cfg_ok), "problems": problems,
            "rule": "scripts/select_p5.py run again on the run metrics equals its saved output and the records of docs/decisions.md"}


# ---------------------------------------------------------------------------------------------- G5.3
def g53_from_checkpoint(build, ckpt, flights, tol, phase_config=None, log=None):
    """build: a function that returns the F* model (eval mode, on its device). ckpt: runs/<id>/best.pt (a state_dict). flights: list of (inp, raw) as for check_g4e1."""
    from models.streaming import StreamingModel
    from train.p4_checks import check_g4e1

    ckpt = Path(ckpt)
    if not ckpt.is_file():
        raise FileNotFoundError(f"{ckpt} is missing. The check needs the trained weights.")
    model = build()
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))  # strict
    model.eval()
    sm = StreamingModel(model, phase_config)
    res = check_g4e1(sm, flights, tol, log=log)
    res["weights"] = {"file": str(ckpt.name), "run": ckpt.parent.name, "sha256": sha256_file(ckpt), "model": model.config["model"], "n_params": model.n_params,
                      "phase_delta": bool(model.phase_delta)}
    res["rule"] = "stream R and last logits equal parallel R and logits, relative error <= TOL_REL_EQUIV (fp32), trained weights"
    return res


def load_flights(store, tr, groups, ids, dev):
    """The same loading as train.p4_checks.run_sub_e: the model input of each flight (batch 1) and its raw AltMSL, IAS, VSpd."""
    from data.datasets import make_loader
    from train.inputs import make_inputs

    flights = []
    for fid in ids:
        tr.ids = [fid]
        inp = make_inputs(next(iter(make_loader(tr, 1, shuffle=False))), groups, dev)
        fl = store.load(fid)
        raw = np.stack([np.where(fl.nan_mask[:, c], np.nan, fl.x[:, c]) for c in tr.phase_cols], axis=1).astype(np.float64)
        if raw.shape[0] != int(inp["length_mask"].sum()):
            raise ValueError(f"flight {fid}: the raw phase columns have {raw.shape[0]} rows, the model input {int(inp['length_mask'].sum())}")
        flights.append((inp, raw))
    return flights


def run_g53(runs_root, repo_root=None, device="auto", n_flights=G53_FLIGHTS, log=print):
    import models.grid  # noqa: F401  registers the grid names
    from data import ngafid as ng
    from data.datasets import channel_groups, fold_datasets
    from models.registry import build_model
    from train import train_ngafid as tt
    from train.checks import assert_no_holdout, check_fold
    from train.g31_overfit import pick_flights
    from train.run_p5 import fstar_model, run_id
    from utils.seed import set_seed

    root = Path(repo_root or REPO_ROOT)
    dev = torch.device("cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device))
    backend = "auto" if dev.type == "cuda" else "ref"  # the fused mixer needs CUDA tensors
    tol = tt.load_constants()["architecture"]["TOL_REL_EQUIV"]
    store = ng.NgafidStore()
    check_fold(store, "dev", 0)
    groups = channel_groups(store)
    sizes = {g: len(ix) for g, ix in groups.items()}
    tr, _ = fold_datasets(store, "dev", 0)
    chosen = pick_flights(list(tr.ids), n=n_flights, seed=0)
    assert_no_holdout(chosen, store)
    flights = load_flights(store, tr, groups, chosen, dev)
    name, lr = fstar_model(root)
    ckpt = Path(runs_root) / run_id(name, lr, "dev", 0, 0) / "best.pt"

    def build():
        set_seed(0)
        return build_model(name, sizes, backend=backend).to(dev)

    res = g53_from_checkpoint(build, ckpt, flights, tol, tr.phase_config, log=log)
    res.update({"flight_ids": chosen, "device": str(dev), "backend": backend, "fold": 0, "split": "TRAIN part of DEV fold 0 (DEV only, R14)"})
    return res


# ---------------------------------------------------------------------------------------------- G5.4
def check_g54_runs(runs_root):
    """Every N-CMAPSS run saved the G5.4 check in its config.yaml at its start."""
    from train import run_p5n as rp

    rows, ok = {}, True
    for r in rp.run_list():
        rid = rp.run_id(r["kind"], r["seed"])
        p = Path(runs_root) / rid / "config.yaml"
        try:
            cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
            g = cfg.get("g5_4") if isinstance(cfg, dict) else None
        except OSError:
            g = None
        good = bool(g) and g.get("theta_or_xv_channels") == [] and g.get("n_w") == 4 and g.get("n_x_s") == 14
        rows[rid] = {"saved_check": bool(good), "n_w": (g or {}).get("n_w"), "n_x_s": (g or {}).get("n_x_s")}
        ok = ok and good
    return ok, rows


def check_g54_live(store, stats_path=None):
    """The check on the model file now, and on a real batch of TRAIN segments (the EVAL units are not read)."""
    from data.datasets import NcmapssDataset, collate_ncmapss, ncmapss_stats
    from models.ncmapss_models import INPUT_KEYS, ncmapss_inputs
    from train.train_ncmapss import check_g54

    g = check_g54(store)
    s = ncmapss_stats(store, stats_path) if stats_path else ncmapss_stats(store)
    tr = NcmapssDataset(store, "train", s["mean"], s["std"])
    batch = collate_ncmapss([tr[i] for i in range(min(4, len(tr)))])
    inp = ncmapss_inputs(batch)
    widths = {k: int(v.shape[-1]) for k, v in inp.items() if k.startswith(("x_", "m_"))}
    keys_ok = tuple(inp) == tuple(INPUT_KEYS)
    widths_ok = widths == {"x_operational": 4, "m_operational": 4, "x_monitoring": 14, "m_monitoring": 14, "x_mixed": 0, "m_mixed": 0}
    return {"model_file_channels": g["channels"], "theta_or_xv_channels": g["theta_or_xv_channels"], "input_keys": list(inp), "keys_equal_allowed_list": bool(keys_ok),
            "widths": widths, "widths_ok": bool(widths_ok), "batch_segments": int(len(batch["y"])), "pass": bool(keys_ok and widths_ok and not g["theta_or_xv_channels"])}


def check_g54(runs_root, store=None, stats_path=None):
    from data import ncmapss as nc

    runs_ok, rows = check_g54_runs(runs_root)
    live = check_g54_live(store or nc.NcmapssStore(), stats_path)
    return {"pass": bool(runs_ok and live["pass"]), "runs": rows, "live": live,
            "rule": "no theta and no X_v channel in the model file or the model input; every run saved the check; W 4 and X_s 14 channels"}


# ---------------------------------------------------------------------------------------------- main
def records_note():
    return {
        "R5.1": "Table E1: docs/results/E1.md (scripts/make_e1.py)",
        "R5.2": "reduced by DEC-44: F* seed 0 on 4 folds, seeds 1 and 2 on fold 0; A0 seed 0 only (DEC-43). In docs/results/E1.md",
        "R5.3": "not produced: the F* RANDOM leakage runs were removed by DEC-43 (reduction 2)",
        "R5.4": "Table E2: docs/results/E2.md (scripts/make_e2.py)",
        "R5.5": "Table E3: docs/results/E3.md (python -m train.p5_e3)",
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs-root", default="runs")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--only", default=None, help="comma list of g51,g52,g53,g54 (default all)")
    a = ap.parse_args(argv)
    runs_root = Path(a.runs_root)
    runs_root = runs_root if runs_root.is_absolute() else REPO_ROOT / runs_root
    want = set((a.only or "g51,g52,g53,g54").split(","))
    res = {"phase": "P5", "checks": {}, "records": records_note()}
    fns = {"g51": ("G5.1", lambda: check_g51(runs_root)), "g52": ("G5.2", lambda: check_g52(runs_root)),
           "g53": ("G5.3", lambda: run_g53(runs_root, device=a.device, log=lambda m: print(m, flush=True))), "g54": ("G5.4", lambda: check_g54(runs_root))}
    for key, (name, fn) in fns.items():
        if key not in want:
            continue
        try:
            res["checks"][name] = fn()
        except Exception as e:  # a check that cannot run is a FAIL with the reason, not a silent skip
            res["checks"][name] = {"pass": False, "error": f"{type(e).__name__}: {e}"}
        c = res["checks"][name]
        print(f"{name}: {'PASS' if c['pass'] else 'FAIL'}", flush=True)
        if not c["pass"]:
            print("  " + json.dumps({k: v for k, v in c.items() if k in ("error", "missing", "problems", "counts", "max_rel_err", "tolerance")}, default=str), flush=True)
    res["pass"] = bool(res["checks"]) and all(c["pass"] for c in res["checks"].values())
    out = Path(a.out)
    out = out if out.is_absolute() else REPO_ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, default=str) + "\n", encoding="utf-8")
    g3 = res["checks"].get("G5.3")
    if g3 and "max_rel_err" in g3:
        print("G5.3 worst relative errors:", json.dumps(g3["max_rel_err"]), "tolerance", g3["tolerance"], "flights", g3["n_flights"])
    print("P5 checks:", "ALL PASS" if res["pass"] else "FAIL", "->", out)
    return 0 if res["pass"] else 3


if __name__ == "__main__":
    sys.exit(main())
